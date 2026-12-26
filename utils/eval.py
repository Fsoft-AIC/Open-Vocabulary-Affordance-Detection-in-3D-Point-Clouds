import torch


@torch.no_grad()
def evaluation(model, dataset, affordances, batch_size=16, log=print):
    """Evaluate the detection of the given affordance texts, one per class of the dataset. Return the mIoU."""
    model.eval()
    num_classes = len(affordances)
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long, device='cuda')     # [label, prediction]
    for xyz, labels, samples in dataset.batches(batch_size, model.sample_points):
        predictions = model(xyz, affordances, samples).argmax(dim=1)
        confusion += torch.bincount((labels * num_classes + predictions).flatten(),
                                    minlength=num_classes ** 2).view(num_classes, num_classes)

    confusion = confusion.double()
    correct, seen = confusion.diag(), confusion.sum(dim=1)
    IoU = correct / (seen + confusion.sum(dim=0) - correct)
    mIoU, acc, mAcc = IoU.mean().item(), (correct.sum() / seen.sum()).item(), (correct / seen).mean().item()
    log(f'mIoU: {mIoU:.4f}, Acc: {acc:.4f}, mAcc: {mAcc:.4f}')
    log('IoU: ' + ', '.join(f'{text} {iou:.3f}' for text, iou in zip(affordances, IoU.tolist())))
    return mIoU
