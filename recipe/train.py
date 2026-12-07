import math
import os
import torch
from torch import nn


def run_epoch(model, dataloader, criterion, device, optimizer=None, scheduler=None):
    model.train(optimizer is not None)
    nll = nn.CrossEntropyLoss(ignore_index=model.tgt_pad_idx, reduction='sum')
    total_loss = 0.0
    total_nll = 0.0
    total_tokens = 0

    for src, src_mask, tgt, tgt_mask in dataloader:
        src = src.to(device)
        tgt = tgt.to(device)
        inputs = tgt[:, :-1]
        targets = tgt[:, 1:].reshape(-1)
        tokens = (targets != model.tgt_pad_idx).sum().item()
        if tokens == 0:
            continue

        if optimizer is not None:
            optimizer.zero_grad()
            outputs = model(src, inputs)
            outputs = outputs.reshape(-1, outputs.shape[-1])
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        else:
            with torch.no_grad():
                outputs = model(src, inputs)
                outputs = outputs.reshape(-1, outputs.shape[-1])
                loss = criterion(outputs, targets)

        total_loss += loss.item() * tokens
        total_nll += nll(outputs.detach(), targets).item()
        total_tokens += tokens

    return total_loss / total_tokens, math.exp(total_nll / total_tokens)


def train(model, train_loader, val_loader, epochs=15, lr=0.001,
          label_smoothing=0.1, checkpoint_dir='checkpoints', device=None,
          warmup_steps=0, save_best=True):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = None
    if warmup_steps > 1:
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1 / warmup_steps, end_factor=1.0,
            total_iters=warmup_steps - 1)
    criterion = nn.CrossEntropyLoss(ignore_index=model.tgt_pad_idx,
                                    label_smoothing=label_smoothing)
    os.makedirs(checkpoint_dir, exist_ok=True)
    history = {'train_loss': [], 'val_loss': [],
               'train_perplexity': [], 'val_perplexity': []}

    best_ppl = float('inf')

    for epoch in range(1, epochs + 1):
        train_loss, train_ppl = run_epoch(model, train_loader, criterion,
                                          device, optimizer, scheduler)
        val_loss, val_ppl = run_epoch(model, val_loader, criterion, device)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_perplexity'].append(train_ppl)
        history['val_perplexity'].append(val_ppl)

        improved = save_best and val_ppl < best_ppl
        if improved or epoch == epochs:
            checkpoint = {'epoch': epoch, 'model_state_dict': model.state_dict(),
                          'optimizer_state_dict': optimizer.state_dict(),
                          'history': history}
            if scheduler is not None:
                checkpoint['scheduler_state_dict'] = scheduler.state_dict()
            if improved:
                best_ppl = val_ppl
                torch.save(checkpoint, os.path.join(checkpoint_dir, 'best.pt'))
            if epoch == epochs:
                torch.save(checkpoint, os.path.join(checkpoint_dir, f'epoch_{epoch}.pt'))

        print(f'Epoch {epoch}/{epochs} | Train loss: {train_loss:.4f} | '
              f'Val loss: {val_loss:.4f} | Train PPL: {train_ppl:.2f} | '
              f'Val PPL: {val_ppl:.2f}')

    return history


def greedy_decode(model, src, bos_idx, eos_idx, max_length=None):
    with torch.no_grad():
        model.eval()
        device = next(model.parameters()).device
        src = src.to(device)
        if max_length is None:
            max_length = model.max_tgt_length
        max_length = min(max_length, model.max_tgt_length)
        memory = model.encode(src)
        tgt = torch.full((src.shape[0], 1), bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(src.shape[0], dtype=torch.bool, device=device)

        for _ in range(max_length - 1):
            outputs = model.decode(tgt, memory)
            scores = outputs[:, -1, :]
            scores[:, model.tgt_pad_idx] = -float('inf')
            scores[:, bos_idx] = -float('inf')
            next_token = scores.argmax(dim=-1)
            next_token[finished] = model.tgt_pad_idx
            tgt = torch.cat((tgt, next_token.unsqueeze(1)), dim=1)
            finished = finished | (next_token == eos_idx)
            if finished.all():
                break

        return tgt


def beam_search(model, src, bos_idx, eos_idx, beam_size=5, max_length=None):
    with torch.no_grad():
        model.eval()
        device = next(model.parameters()).device
        src = src.to(device)
        if max_length is None:
            max_length = model.max_tgt_length
        max_length = min(max_length, model.max_tgt_length)
        memory = model.encode(src)
        results = []

        for i in range(src.shape[0]):
            beams = [(torch.tensor([[bos_idx]], device=device), 0.0)]

            for _ in range(max_length - 1):
                candidates = []
                for tokens, score in beams:
                    if tokens[0, -1].item() == eos_idx:
                        candidates.append((tokens, score))
                        continue

                    outputs = model.decode(tokens, memory[i:i + 1])
                    scores = torch.log_softmax(outputs[0, -1], dim=-1)
                    scores[model.tgt_pad_idx] = -float('inf')
                    scores[bos_idx] = -float('inf')
                    values, indices = scores.topk(min(beam_size, scores.numel() - 2))

                    for value, index in zip(values, indices):
                        sequence = torch.cat((tokens, index.reshape(1, 1)), dim=1)
                        candidates.append((sequence, score + value.item()))

                candidates.sort(key=lambda x: x[1], reverse=True)
                beams = candidates[:beam_size]
                if all(tokens[0, -1].item() == eos_idx for tokens, _ in beams):
                    break

            results.append(beams[0][0].squeeze(0))

        max_len = max(len(sequence) for sequence in results)
        padded = torch.full((len(results), max_len), model.tgt_pad_idx,
                            dtype=torch.long, device=device)
        for i in range(len(results)):
            padded[i, :len(results[i])] = results[i]

        return padded
