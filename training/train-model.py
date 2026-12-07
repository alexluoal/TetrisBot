import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_dataset(paths, split):
    inputs, targets, seeds = [], [], set()
    settings = None
    for path in paths:
        with path.open() as source:
            header = json.loads(source.readline())
            if header['split'] != split or header['encoding'] != 'teti-placement-v1':
                raise ValueError(f'{path}: incompatible dataset split or encoding')
            shard_seeds = set(header['seeds'])
            if seeds & shard_seeds:
                raise ValueError(f'{path}: duplicate seeds in {split} shards')
            seeds.update(shard_seeds)
            metadata = {key: value for key, value in header.items() if key not in ('split', 'seeds', 'collection')}
            if settings is not None and metadata != settings:
                raise ValueError(f'{path}: inconsistent teacher or encoding')
            settings = metadata
            for line in source:
                row = json.loads(line)
                if row['seed'] not in shard_seeds or len(row['input']) != header['inputSize']:
                    raise ValueError(f'{path}: invalid training example')
                inputs.append(np.asarray(row['input'], dtype=np.float32))
                if header.get('kind') == 'residual' and header['labelVersion'] == 3:
                    targets.append([row['estimatedStrategicValue'], row['strategicScore']])
                elif header.get('kind') == 'residual' and header['labelVersion'] == 2:
                    targets.append([row['estimatedValue'], row['heuristicScore']])
                elif header.get('kind') == 'residual':
                    targets.append(row['targetResidual'] / header['residualScale'])
                else:
                    targets.append(row['target'])
    x = np.asarray(inputs, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)
    if not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f'{split}: expected nonempty, finite examples')
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    return x, y, seeds, settings


def calibrate_utility(targets):
    lower, median, upper = np.quantile(targets, [0.25, 0.5, 0.75], axis=0)
    utility_width, heuristic_width = upper - lower
    scale = float(heuristic_width / utility_width) if utility_width > 0 and heuristic_width > 0 else 1.0
    return {'scale': scale, 'offset': float(median[1] - scale * median[0])}


def residual_targets(targets, calibration, residual_scale):
    estimate = calibration['offset'] + calibration['scale'] * targets[:, 0]
    return ((estimate - targets[:, 1]) / residual_scale).reshape(-1, 1)


def forward(inputs, params):
    weight1, bias1, weight2, bias2, weight3, bias3 = params
    hidden1 = np.maximum(inputs @ weight1.T + bias1, 0)
    hidden2 = np.maximum(hidden1 @ weight2.T + bias2, 0)
    return hidden1, hidden2, hidden2 @ weight3.T + bias3


def bounded_prediction(raw, limit):
    return limit * np.tanh(raw / limit) if limit is not None else raw


def mse(inputs, targets, params, limit):
    error = bounded_prediction(forward(inputs, params)[-1], limit) - targets
    return float(np.mean(error ** 2))


def train(args, train_x, train_y, val_x, val_y, settings, previous):
    sizes = [train_x.shape[1], 128, 64, 1]
    rng = np.random.default_rng(args.seed)
    limit = settings['correctionLimit'] / settings['residualScale'] if 'correctionLimit' in settings else None
    params = []
    for fan_in, fan_out in zip(sizes, sizes[1:]):
        params.extend([rng.normal(0, math.sqrt(2 / fan_in), (fan_out, fan_in)).astype(np.float32),
                       np.zeros(fan_out, dtype=np.float32)])
    if settings.get('kind') == 'residual':
        if previous:
            if previous['encoding'] != settings['encoding'] or previous['sizes'] != sizes:
                raise ValueError('Initialization model has incompatible architecture or encoding')
            continuing = previous.get('kind') == 'residual'
            if continuing and (previous['teacher'] != settings['teacher'] or
                               previous['residualScale'] != settings['residualScale'] or
                               previous.get('correctionLimit') != settings.get('correctionLimit') or
                               previous['labelVersion'] != settings['labelVersion']):
                raise ValueError('Residual checkpoint uses a different baseline or label format')
            count = 3 if continuing else 2
            for i, layer in enumerate(previous['layers'][:count]):
                params[2 * i] = np.asarray(layer['weights'], dtype=np.float32).reshape(sizes[i + 1], sizes[i])
                params[2 * i + 1] = np.asarray(layer['bias'], dtype=np.float32).reshape(sizes[i + 1])
        else:
            continuing = False
        if not continuing:
            params[-2].fill(0)
            params[-1].fill(0)
    first_moments = [np.zeros_like(param) for param in params]
    second_moments = [np.zeros_like(param) for param in params]
    best_epoch = 0
    history = []
    if settings.get('kind') == 'residual':
        best_loss = mse(val_x, val_y, params, limit)
        best_params = [param.copy() for param in params]
        history.append({'epoch': 0, 'trainMSE': mse(train_x, train_y, params, limit), 'validationMSE': best_loss})
    else:
        best_loss, best_params = math.inf, None
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(train_y))
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            inputs, targets = train_x[indices], train_y[indices]
            hidden1, hidden2, raw = forward(inputs, params)
            predictions = bounded_prediction(raw, limit)

            # Backpropagate the MSE derivative through each linear layer and ReLU.
            output_grad = (predictions - targets) * (2 / len(indices))
            if limit is not None:
                output_grad *= 1 - (predictions / limit) ** 2
            hidden2_grad = (output_grad @ params[4]) * (hidden2 > 0)
            hidden1_grad = (hidden2_grad @ params[2]) * (hidden1 > 0)
            gradients = [hidden1_grad.T @ inputs, hidden1_grad.sum(axis=0),
                         hidden2_grad.T @ hidden1, hidden2_grad.sum(axis=0),
                         output_grad.T @ hidden2, output_grad.sum(axis=0)]

            step += 1
            for param, grad, first, second in zip(params, gradients, first_moments, second_moments):
                first *= 0.9
                first += 0.1 * grad
                second *= 0.999
                second += 0.001 * grad ** 2
                corrected_first = first / (1 - 0.9 ** step)
                corrected_second = second / (1 - 0.999 ** step)
                param -= args.learning_rate * corrected_first / (np.sqrt(corrected_second) + 1e-8)

        train_loss = mse(train_x, train_y, params, limit)
        val_loss = mse(val_x, val_y, params, limit)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ValueError('Training loss diverged')
        history.append({'epoch': epoch, 'trainMSE': train_loss, 'validationMSE': val_loss})
        print(f'Epoch {epoch}: train MSE {train_loss:.6f}, validation MSE {val_loss:.6f}', flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_params = [param.copy() for param in params]
        if epoch - best_epoch >= args.patience:
            break

    layers = [{'weights': weight.ravel().tolist(), 'bias': bias.tolist()}
              for weight, bias in zip(best_params[::2], best_params[1::2])]
    # A reference prediction makes the exported row-major layout verifiable in JavaScript.
    reference = {'input': val_x[0].tolist(), 'score': float(forward(val_x[:1], best_params)[-1][0, 0])}
    return sizes, layers, best_epoch, history, reference


def main():
    parser = argparse.ArgumentParser(description='Train the Teti board evaluator with mini-batch Adam and MSE')
    parser.add_argument('--train', type=Path, nargs='+', required=True)
    parser.add_argument('--validation', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=467)
    parser.add_argument('--initialize', type=Path, help='Initialize from an imitation model or continue a residual checkpoint')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.seed < 0 or not 0 < args.learning_rate < math.inf:
        parser.error('Invalid training hyperparameters')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')

    train_x, train_y, train_seeds, settings = load_dataset(args.train, 'train')
    val_x, val_y, val_seeds, val_settings = load_dataset(args.validation, 'validation')
    if settings != val_settings or train_seeds & val_seeds:
        parser.error('Training and validation require the same settings and disjoint seeds')

    previous = None
    if args.initialize and settings.get('kind') == 'residual':
        with args.initialize.open() as source:
            previous = json.load(source)
    calibration = None
    if settings.get('kind') == 'residual' and settings['labelVersion'] in (2, 3):
        if previous and previous.get('kind') == 'residual':
            calibration = previous.get('utilityCalibration')
            if not calibration:
                parser.error('Continuation requires a checkpoint with frozen utility calibration')
        else:
            calibration = calibrate_utility(train_y)
        train_y = residual_targets(train_y, calibration, settings['residualScale'])
        val_y = residual_targets(val_y, calibration, settings['residualScale'])
        if 'correctionLimit' in settings:
            limit = settings['correctionLimit'] / settings['residualScale']
            train_y = np.clip(train_y, -limit, limit)
            val_y = np.clip(val_y, -limit, limit)

    sizes, layers, best_epoch, history, reference = train(args, train_x, train_y, val_x, val_y, settings, previous)
    report = {
        'version': 1, 'kind': 'neural', 'encoding': settings['encoding'], 'sizes': sizes, 'layers': layers,
        'teacher': settings['teacher'], 'labelVersion': settings['labelVersion'],
        'training': {'samples': len(train_y), 'seeds': sorted(train_seeds)},
        'validation': {'samples': len(val_y), 'seeds': sorted(val_seeds),
                       'meanBaselineMSE': float(np.mean((val_y - train_y.mean()) ** 2))},
        'optimizer': {'name': 'Adam', 'learningRate': args.learning_rate, 'batchSize': args.batch_size,
                      'seed': args.seed, 'patience': args.patience, 'maxEpochs': args.epochs},
        'bestEpoch': best_epoch, 'history': history, 'reference': reference,
    }
    if settings.get('kind') == 'residual':
        report.update(kind='residual', residualScale=settings['residualScale'], horizon=settings['horizon'],
                      initialization=args.initialize.name if args.initialize else 'random hidden layers')
        if calibration:
            report['utilityCalibration'] = calibration
        if 'correctionLimit' in settings:
            report['correctionLimit'] = settings['correctionLimit']
        report['validation']['zeroCorrectionMSE'] = float(np.mean(val_y ** 2))
    else:
        report['labelDepth'] = settings['labelDepth']
    with args.output.open('x') as output:
        json.dump(report, output, separators=(',', ':'), allow_nan=False)
        output.write('\n')
    print(f'Saved epoch {best_epoch} to {args.output}')


if __name__ == '__main__':
    main()
