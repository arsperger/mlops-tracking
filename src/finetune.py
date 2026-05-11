"""DVC-стадия finetune_v2: качаем базовую модель из S3, дообучаем на Train_2,
оцениваем на Test_2, сохраняем v2 локально и в S3."""
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.data import build_loaders
from src.engine import train_epoch, validate
from src.model import load_checkpoint, save_checkpoint
from src.s3_utils import download_from_s3, upload_to_s3


def main():
    params = yaml.safe_load(open('params.yaml'))
    p = params['finetune_v2']
    base = params['train_v1']
    common = params['common']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Скачиваем базовую модель из S3 (требование ДЗ)
    base_local = p['base_checkpoint_local']
    download_from_s3(base['s3_key'], base_local, bucket=common['s3_bucket'])

    model = load_checkpoint(base_local, device=str(device))
    print('Loaded base model from S3')

    train_ds, test_ds, train_loader, test_loader = build_loaders(
        train_csv=p['train_csv'], train_root=p['train_root'],
        test_csv=p['test_csv'], test_root=p['test_root'],
        batch_size=p['batch_size'], image_size=common['image_size'],
        num_workers=common['num_workers'],
    )
    print(f'Finetune set: {len(train_ds)}  Test set: {len(test_ds)}')

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=p['lr'])
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=p['scheduler_step_size'], gamma=p['scheduler_gamma'],
    )

    run_name = f"resnet18_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir=f'my_logs/{run_name}')
    writer.add_text('hparams', '```json\n' + json.dumps(p, indent=2) + '\n```', 0)

    train_metrics_per_epoch = []
    test_metrics_per_epoch = []
    for epoch in range(p['num_epochs']):
        print(f'\nEpoch {epoch + 1}/{p["num_epochs"]}')
        tr = train_epoch(model, train_loader, criterion, optimizer, device,
                         writer=writer, epoch=epoch)
        scheduler.step()
        te = validate(model, test_loader, criterion, device)
        train_metrics_per_epoch.append(tr)
        test_metrics_per_epoch.append(te)
        for k, v in tr.items():
            writer.add_scalar(f'train/{k}', v, epoch)
        for k, v in te.items():
            writer.add_scalar(f'test/{k}', v, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)
        print(f'  train: {tr}')
        print(f'  test : {te}')

    final_test = test_metrics_per_epoch[-1]
    final_train = train_metrics_per_epoch[-1]
    print(f'Final test (v2): {final_test}')
    writer.add_hparams(
        {k: v for k, v in p.items() if isinstance(v, (int, float, str, bool))},
        {f'final/test_{k}': v for k, v in final_test.items()},
    )
    writer.flush()
    writer.close()

    Path(p['checkpoint']).parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, p['checkpoint'],
                    epochs_trained=p['num_epochs'], hparams=p,
                    final_train_metrics=final_train,
                    final_test_metrics=final_test,
                    base_model_s3=f"s3://{common['s3_bucket']}/{base['s3_key']}")
    print(f'Saved checkpoint -> {p["checkpoint"]}')

    upload_to_s3(p['checkpoint'], p['s3_key'], bucket=common['s3_bucket'])

    Path(p['metrics_path']).parent.mkdir(parents=True, exist_ok=True)
    with open(p['metrics_path'], 'w') as f:
        json.dump({
            'train': final_train,
            'test': final_test,
            'per_epoch': {
                'train': train_metrics_per_epoch,
                'test': test_metrics_per_epoch,
            },
        }, f, indent=2)
    print(f'Saved metrics -> {p["metrics_path"]}')


if __name__ == '__main__':
    main()
