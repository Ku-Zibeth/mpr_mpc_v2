import torch
from planning.evaluator import TrajectoryWorldModelEvaluator, td_math


class DecomposedValue:
    """Same decoded rewards, mask, actor mean and full ensemble as WMElite."""
    def __init__(self, evaluator, horizon=5, kappa=1., eta=0., capture_q=True):
        self.evaluator=TrajectoryWorldModelEvaluator(evaluator.agent,horizon)
        self.horizon=horizon;self.kappa=float(kappa);self.eta=float(eta)
        self.capture_q=bool(capture_q)

    @torch.no_grad()
    def __call__(self,z0,applied_actions,task=None):
        e=self.evaluator;a=applied_actions.to(e.agent.device,dtype=torch.float32)
        if a.ndim!=3 or a.shape[1:]!=(self.horizon,int(e.agent.cfg.action_dim)):
            raise ValueError('WM input must be feedback-applied [K,H,2]')
        if not torch.isfinite(a).all() or (a.abs()>1).any():raise ValueError('Invalid actual control sequence')
        z=z0.reshape(1,-1).to(a.device).expand(len(a),-1);m=e.agent.model;m.eval()
        d=a.new_ones((len(a),1));end=torch.zeros_like(d);total=torch.zeros_like(d)
        rewards=[];contributions=[];masks=[];latents=[]
        for t in range(self.horizon):
            r=td_math.two_hot_inv(m.reward(z,a[:,t],task),e.agent.cfg)
            piece=d*(1-end)*r;total+=piece
            rewards.append(r[:,0]);contributions.append(piece[:,0]);masks.append((1-end)[:,0])
            z=m.next(z,a[:,t],task);latents.append(z)
            d*=e._discount(task,a)
            if bool(e.agent.cfg.episodic) and getattr(m,'_termination',None) is not None:
                end=(end+(m.termination(z,task)>.5)).clamp_max(1)
        if self.capture_q or self.kappa!=0:
            q,sd,action,qs=e._terminal_prediction(z,a,task,'policy_mean','ensemble_mean',None,True)
        else:
            q=a.new_full((len(a),1),float('nan'));sd=q.clone();action=a.new_full((len(a),2),float('nan'))
            qs=a.new_full((int(getattr(e.agent.cfg,'num_q',5)),len(a),1),float('nan'))
        terminal_discount=d*(1-end);discounted_q=(terminal_discount*q)[:,0]
        value=total[:,0].clone() if self.kappa==0 else total[:,0]+self.kappa*terminal_discount[:,0]*(q[:,0]-self.eta*sd[:,0])
        return dict(scores=value,prefix_reward=total[:,0],reward_sequence=torch.stack(rewards,1),
            discounted_reward_sequence=torch.stack(contributions,1),survival_masks=torch.stack(masks,1),
            terminal_q=q[:,0],discounted_terminal_q=discounted_q,q_std=sd[:,0],
            q_members=qs[:,:,0].T,terminal_discount=terminal_discount[:,0],terminal_action=action,
            terminal_latent=z,latent_sequence=torch.stack(latents,1))
