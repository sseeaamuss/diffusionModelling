"""
This code follows a tutorial from 
https://papers-100-lines.medium.com/diffusion-models-from-scratch-tutorial-in-100-lines-of-pytorch-code-5dac9f472f1c
https://github.com/Sohl-Dickstein/Diffusion-Probabilistic-Models/blob/master/README.md
"""
import torch


def forward_process(self, x0, t):

    t = t -1 
    beta_forward = self.beta[t]
    alpha_forward = self.alpha[t]
    alpha_cum_forward = self.alpha_bar[t]
    xt = x0 * torch.sqrt(alpha_cum_forward) + torch.randn_like(x0) * torch.sqrt(1. - alpha_cum_forward)

    mu1_scl = torch.sqrt(alpha_cum_forward / alpha_forward)
    mu2_scl = 1. / torch.sqrt(alpha_forward)

    cov1 = 1. - alpha_cum_forward / alpha_forward
    cov2 = beta_forward / alpha_forward
    lam = 1. / cov1 + 1. / cov2
    mu = (x0 * mu1_scl / cov1 + xt * mu2_scl / cov2) / lam
    sigma = torch.sqrt(1. / lam)

    return mu, sigma, xt



def reverse(self, xt, t):

        t = t - 1  # Start indexing at 0
        if t == 0: return None, None, xt
        mu, h = self.model(xt, t).chunk(2, dim=1)
        sigma = torch.sqrt(torch.exp(h))
        samples = mu + torch.randn_like(xt) * sigma
        return mu, sigma, samples