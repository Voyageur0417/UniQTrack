import torch


class Kalman:
    """A: normalized cxcywh constant velocity; all filter operations external to AD."""
    @staticmethod
    def matrices(like):
        eye = torch.eye(8, device=like.device, dtype=like.dtype)
        transition = eye.clone()
        transition[:4, 4:] = torch.eye(4, device=like.device, dtype=like.dtype)
        h = eye[:4]
        q = torch.diag(like.new_tensor([1e-5]*4 + [1e-4]*4))
        r = torch.eye(4, device=like.device, dtype=like.dtype)*1e-3
        return eye, transition, h, q, r

    @torch.no_grad()
    def initialize(self, box):
        return torch.cat((box.detach(), torch.zeros_like(box))), torch.diag(box.new_tensor([1e-3]*4+[1e-2]*4))

    @torch.no_grad()
    def predict(self, mean, covariance):
        _, f, _, q, _ = self.matrices(mean)
        return f @ mean.detach(), f @ covariance.detach() @ f.T + q

    @torch.no_grad()
    def update(self, mean, covariance, observation):
        eye, _, h, _, r = self.matrices(mean)
        innovation_cov = h @ covariance @ h.T + r
        gain = torch.linalg.solve(innovation_cov, h @ covariance).T
        updated_mean = mean + gain @ (observation.detach() - h @ mean)
        a = eye - gain @ h
        # B: numerically stable Joseph form, mathematically equivalent linear update.
        updated_cov = a @ covariance @ a.T + gain @ r @ gain.T
        return updated_mean.detach(), ((updated_cov + updated_cov.T)/2).detach()
