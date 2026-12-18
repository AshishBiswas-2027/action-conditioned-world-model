"""Run from the experiment directory. Change output folder for each new protocol."""
import argparse
from pathlib import Path
import torch
from data import generate
from train import fit, reconstruction
from vision import Vision
from dynamics import Dynamics, prediction_loss


def main():
    """Use matched initial weights, episode order and budgets on CPU or one GPU."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('runs'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--vision', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument("--extra", type=int, default=0)
    args = parser.parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    print(device, torch.__version__, args)
    data = generate()
    torch.manual_seed(args.seed)
    vision = fit('vision', Vision(), reconstruction, data, args.folder,
                 args.vision, device, args.seed)
    models = {}
    for name in ['blind', 'action']:
        torch.manual_seed(args.seed)
        model = Dynamics(vision, conditioned=name == 'action')
        models[name] = fit(name, model, prediction_loss, data, args.folder,
                           args.epochs, device, args.seed)


    from evaluate import evaluate
    evaluate(vision, models, data, args.folder, device)
    from intervene import compare
    compare(models, data, args.folder, device)
    from planning import plan
    plan(models["action"], data, args.folder, device)
    if args.extra:
        from stochastic import PatchVAE, RSSM, diagnose, vae_loss, rssm_loss
        torch.manual_seed(args.seed)
        vae = fit("vae", PatchVAE(), vae_loss, data, args.folder, args.extra, device, args.seed)
        torch.manual_seed(args.seed)
        rssm = fit("rssm", RSSM(vision), rssm_loss, data, args.folder, args.extra, device, args.seed)
        diagnose(vae, rssm, data, args.folder, device)

if __name__ == '__main__':
    main()
