# Copyright (c) 2017 Ilya Kostrikov
#
# Licensed under the MIT License;
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://opensource.org/licenses/MIT
#
# This file is a modified version of:
# https://github.com/rraileanu/auto-drac/blob/master/ucb_rl2_meta/model.py
#
# Copyright (c) Meta Platforms, Inc. All Rights Reserved

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from level_replay.distributions import Categorical
from level_replay.utils import init
from level_replay.envs import PROCGEN_ENVS
from level_replay.mamba_core import MambaStack, MambaConfig


def init_(m):
    return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0))


def init_relu_(m):
    return init(
        m,
        nn.init.orthogonal_,
        lambda x: nn.init.constant_(x, 0),
        nn.init.calculate_gain("relu"),
    )


def init_tanh_(m):
    return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), np.sqrt(2))


def apply_init_(modules):
    """
    Initialize NN modules
    """
    for m in modules:
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


def model_for_env_name(args, env):
    if args.env_name in PROCGEN_ENVS:
        if args.arch == "simple":
            model = SimplePolicy(env.observation_space.shape, env.action_space.n)
        else:
            model = Policy(
                env.observation_space.shape,
                env.action_space.n,
                arch=args.arch,
                base_kwargs={"recurrent": False, "hidden_size": args.hidden_size},
            )
    elif args.env_name.startswith("MiniGrid"):
        model = MinigridPolicy(env.observation_space.shape, env.action_space.n, arch=args.arch)
    else:
        raise ValueError(f"Unsupported env {env}")

    return model


class Flatten(nn.Module):
    """
    Flatten a tensor
    """

    def forward(self, x):
        return x.reshape(x.size(0), -1)


class L2Pool(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.pool = nn.AvgPool2d(*args, **kwargs)
        self.n = self.pool.kernel_size ** 2

    def forward(self, x):
        return torch.sqrt(self.pool(x ** 2) * self.n)


class Conv2d_tf(nn.Conv2d):
    """
    Conv2d with the padding behavior from TF
    """

    def __init__(self, *args, **kwargs):
        super(Conv2d_tf, self).__init__(*args, **kwargs)
        self.padding = kwargs.get("padding", "SAME")

    def _compute_padding(self, input, dim):
        input_size = input.size(dim + 2)
        filter_size = self.weight.size(dim + 2)
        effective_filter_size = (filter_size - 1) * self.dilation[dim] + 1
        out_size = (input_size + self.stride[dim] - 1) // self.stride[dim]
        total_padding = max(0, (out_size - 1) * self.stride[dim] + effective_filter_size - input_size)
        additional_padding = int(total_padding % 2 != 0)

        return additional_padding, total_padding

    def forward(self, input):
        if self.padding == "VALID":
            return F.conv2d(
                input,
                self.weight,
                self.bias,
                self.stride,
                padding=0,
                dilation=self.dilation,
                groups=self.groups,
            )
        rows_odd, padding_rows = self._compute_padding(input, dim=0)
        cols_odd, padding_cols = self._compute_padding(input, dim=1)
        if rows_odd or cols_odd:
            input = F.pad(input, [0, cols_odd, 0, rows_odd])

        return F.conv2d(
            input,
            self.weight,
            self.bias,
            self.stride,
            padding=(padding_rows // 2, padding_cols // 2),
            dilation=self.dilation,
            groups=self.groups,
        )


class Policy(nn.Module):
    """
    Actor-Critic module
    """

    def __init__(self, obs_shape, num_actions, arch="small", base_kwargs=None):
        super(Policy, self).__init__()

        if base_kwargs is None:
            base_kwargs = {}

        if len(obs_shape) == 3:
            if arch == "small":
                base = SmallNetBase
            else:
                base = ResNetBase
        elif len(obs_shape) == 1:
            base = MLPBase

        self.base = base(obs_shape[0], **base_kwargs)
        self.dist = Categorical(self.base.output_size, num_actions)

    @property
    def is_recurrent(self):
        return self.base.is_recurrent

    @property
    def recurrent_hidden_state_size(self):
        """Size of rnn_hx."""
        return self.base.recurrent_hidden_state_size

    def forward(self, inputs, rnn_hxs, masks):
        raise NotImplementedError

    def act(self, inputs, rnn_hxs, masks, deterministic=False):
        value, actor_features, rnn_hxs = self.base(inputs, rnn_hxs, masks)
        dist = self.dist(actor_features)

        if deterministic:
            action = dist.mode()
        else:
            action = dist.sample()

        # action_log_probs = dist.log_probs(action)
        action_log_dist = dist.logits

        return value, action, action_log_dist, rnn_hxs

    def get_value(self, inputs, rnn_hxs, masks):
        value, _, _ = self.base(inputs, rnn_hxs, masks)
        return value

    def evaluate_actions(self, inputs, rnn_hxs, masks, action):
        value, actor_features, rnn_hxs = self.base(inputs, rnn_hxs, masks)
        dist = self.dist(actor_features)

        action_log_probs = dist.log_probs(action)
        dist_entropy = dist.entropy().mean()

        return value, action_log_probs, dist_entropy, rnn_hxs

    def effective_rank(self, delta=0.01):
        _, s, _ = torch.svd(self.base.fc.weight)
        diag_sum = torch.sum(s)
        partial_sum = s[0]
        k = 0
        while (partial_sum / diag_sum) < (1 - delta):
            k += 1
            partial_sum += s[k]
        return k


class SimplePolicy(nn.Module):
    """
    Actor-Critic module
    """

    def __init__(self, obs_shape, num_actions, arch="small", base_kwargs=None):
        super(SimplePolicy, self).__init__()

        self.conv1 = Conv2d_tf(3, 16, kernel_size=7, stride=1, padding="SAME")
        self.pool1 = L2Pool(kernel_size=2, stride=2)
        self.conv2a = Conv2d_tf(16, 32, kernel_size=5, stride=1, padding="SAME")
        self.conv2b = Conv2d_tf(32, 32, kernel_size=5, stride=1, padding="SAME")
        self.pool2 = L2Pool(kernel_size=2, stride=2)
        self.conv3 = Conv2d_tf(32, 32, kernel_size=7, stride=1, padding="SAME")
        self.pool3 = L2Pool(kernel_size=2, stride=2)
        self.conv4 = Conv2d_tf(32, 32, kernel_size=7, stride=1, padding="SAME")
        self.pool4 = L2Pool(kernel_size=2, stride=2)
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, 512)
        self.critic = nn.Linear(512, 1)
        self.dist = Categorical(512, num_actions)

    def forward(self, inputs):
        x = self.pool1(F.relu(self.conv1(inputs)))
        x = self.pool2(F.relu(self.conv2b(F.relu(self.conv2a(x)))))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.pool4(F.relu(self.conv4(x)))
        x = self.flat(x)
        x = F.relu(self.fc1(x))
        actor_features = F.relu(self.fc2(x))
        value = self.critic(actor_features)

        return value

    def act(self, inputs, deterministic=False):
        x = self.pool1(F.relu(self.conv1(inputs)))
        x = self.pool2(F.relu(self.conv2b(F.relu(self.conv2a(x)))))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.pool4(F.relu(self.conv4(x)))
        x = self.flat(x)
        x = F.relu(self.fc1(x))
        actor_features = F.relu(self.fc2(x))

        value = self.critic(actor_features)
        dist = self.dist(actor_features)

        if deterministic:
            action = dist.mode()
        else:
            action = dist.sample()

        action_log_dist = dist.logits

        return value, action, action_log_dist

    def get_value(self, inputs):
        value = self.forward(inputs)
        return value

    def evaluate_actions(self, inputs, action):
        x = self.pool1(F.relu(self.conv1(inputs)))
        x = self.pool2(F.relu(self.conv2b(F.relu(self.conv2a(x)))))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.pool4(F.relu(self.conv4(x)))
        x = self.flat(x)
        x = F.relu(self.fc1(x))

        actor_features = F.relu(self.fc2(x))
        value = self.critic(actor_features)

        dist = self.dist(actor_features)

        action_log_probs = dist.log_probs(action)
        dist_entropy = dist.entropy().mean()

        return value, action_log_probs, dist_entropy

    def effective_rank(self, delta=0.01):
        _, s, _ = torch.svd(self.fc2.weight)
        diag_sum = torch.sum(s)
        partial_sum = s[0]
        k = 0
        while (partial_sum / diag_sum) < (1 - delta):
            k += 1
            partial_sum += s[k]
        return k


class NNBase(nn.Module):
    """
    Actor-Critic network base with a pluggable recurrent core:
      - GRU (legacy)
      - Mamba-style selective SSM (new)
    """

    def __init__(
        self,
        recurrent: bool,
        recurrent_input_size: int,
        hidden_size: int,
        recurrent_type: str = "gru",
        # Mamba hyperparams (used only if recurrent_type == "mamba")
        mamba_d_state: int = 4,
        mamba_d_conv: int = 4,
        mamba_n_layers: int = 1,
        mamba_dt_min: float = 1e-3,
        mamba_dt_max: float = 1e-1,
    ):
        super(NNBase, self).__init__()

        self._hidden_size = hidden_size
        self._recurrent = recurrent
        self._recurrent_type = str(recurrent_type).lower()
        self._recurrent_input_size = int(recurrent_input_size)

        # default for non-recurrent (keeps RolloutStorage interface consistent)
        self._recurrent_hidden_state_size = 1

        if recurrent:
            if self._recurrent_type == "gru":
                self.gru = nn.GRU(recurrent_input_size, hidden_size)
                for name, param in self.gru.named_parameters():
                    if "bias" in name:
                        nn.init.constant_(param, 0)
                    elif "weight" in name:
                        nn.init.orthogonal_(param)
                self._recurrent_hidden_state_size = hidden_size

            elif self._recurrent_type == "rnn":
                # Vanilla RNN (tanh). Kept separate from GRU to avoid changing GRU behavior.
                self.rnn = nn.RNN(recurrent_input_size, hidden_size, nonlinearity="tanh")
                for name, param in self.rnn.named_parameters():
                    if "bias" in name:
                        nn.init.constant_(param, 0)
                    elif "weight" in name:
                        nn.init.orthogonal_(param)
                self._recurrent_hidden_state_size = hidden_size

            elif self._recurrent_type == "mamba":
                # If the input size differs (e.g. MLPBase), project into d_model.
                self.mamba_in_proj = None
                if int(recurrent_input_size) != int(hidden_size):
                    self.mamba_in_proj = nn.Linear(int(recurrent_input_size), int(hidden_size))
                    nn.init.orthogonal_(self.mamba_in_proj.weight)
                    if self.mamba_in_proj.bias is not None:
                        nn.init.constant_(self.mamba_in_proj.bias, 0)

                cfg = MambaConfig(
                    d_model=int(hidden_size),
                    d_state=int(mamba_d_state),
                    d_conv=int(mamba_d_conv),
                    n_layers=int(mamba_n_layers),
                    dt_min=float(mamba_dt_min),
                    dt_max=float(mamba_dt_max),
                )
                self.mamba = MambaStack(cfg)
                self._recurrent_hidden_state_size = self.mamba.state_size

            else:
                raise ValueError(
                    f"Unknown recurrent_type={self._recurrent_type!r}. Use 'gru', 'rnn' or 'mamba'."
                )

    @property
    def is_recurrent(self):
        return self._recurrent

    @property
    def recurrent_hidden_state_size(self):
        if self._recurrent:
            return self._recurrent_hidden_state_size
        return 1

    @property
    def output_size(self):
        return self._hidden_size

    # ---- GRU path (unchanged) ----
    def _forward_gru(self, x, hxs, masks):
        if x.size(0) == hxs.size(0):
            x, hxs = self.gru(x.unsqueeze(0), (hxs * masks).unsqueeze(0))
            x = x.squeeze(0)
            hxs = hxs.squeeze(0)
        else:
            # x is a (T, N, -1) tensor that has been flatten to (T * N, -1)
            N = hxs.size(0)
            T = int(x.size(0) / N)

            # unflatten
            x = x.view(T, N, x.size(1))

            # Same deal with masks
            masks = masks.view(T, N)

            # Let's figure out which steps in the sequence have a zero for any agent
            # We will always assume t=0 has a zero in it as that makes the logic cleaner
            has_zeros = (masks[1:] == 0.0).any(dim=-1).nonzero().squeeze().cpu()

            # +1 to correct the masks[1:]
            if has_zeros.dim() == 0:
                # Deal with scalar
                has_zeros = [has_zeros.item() + 1]
            else:
                has_zeros = (has_zeros + 1).numpy().tolist()

            # add t=0 and t=T to the list
            has_zeros = [0] + has_zeros + [T]

            hxs = hxs.unsqueeze(0)
            outputs = []
            for i in range(len(has_zeros) - 1):
                # We can now process steps that don't have any zeros in masks together!
                # This is much faster
                start_idx = has_zeros[i]
                end_idx = has_zeros[i + 1]

                rnn_scores, hxs = self.gru(x[start_idx:end_idx], hxs * masks[start_idx].view(1, -1, 1))

                outputs.append(rnn_scores)

            # assert len(outputs) == T
            # x is a (T, N, -1) tensor
            x = torch.cat(outputs, dim=0)
            # flatten
            x = x.view(T * N, -1)
            hxs = hxs.squeeze(0)

        return x, hxs

    # ---- Vanilla RNN path (new) ----
    def _forward_rnn(self, x, hxs, masks):
        """
        Same masking/reset contract as _forward_gru, but for nn.RNN (tanh).
        """
        if x.size(0) == hxs.size(0):
            x, hxs = self.rnn(x.unsqueeze(0), (hxs * masks).unsqueeze(0))
            x = x.squeeze(0)
            hxs = hxs.squeeze(0)
        else:
            # x is a (T, N, -1) tensor that has been flattened to (T * N, -1)
            N = hxs.size(0)
            T = int(x.size(0) / N)

            # unflatten
            x = x.view(T, N, x.size(1))

            # Same deal with masks
            masks = masks.view(T, N)

            # Identify sequence boundaries where any agent resets (mask == 0).
            has_zeros = (masks[1:] == 0.0).any(dim=-1).nonzero().squeeze().cpu()

            # +1 to correct the masks[1:]
            if has_zeros.dim() == 0:
                has_zeros = [has_zeros.item() + 1]
            else:
                has_zeros = (has_zeros + 1).numpy().tolist()

            # add t=0 and t=T to the list
            has_zeros = [0] + has_zeros + [T]

            hxs = hxs.unsqueeze(0)
            outputs = []
            for i in range(len(has_zeros) - 1):
                start_idx = has_zeros[i]
                end_idx = has_zeros[i + 1]

                rnn_scores, hxs = self.rnn(
                    x[start_idx:end_idx],
                    hxs * masks[start_idx].view(1, -1, 1),
                )
                outputs.append(rnn_scores)

            x = torch.cat(outputs, dim=0)
            x = x.view(T * N, -1)
            hxs = hxs.squeeze(0)

        return x, hxs

    # ---- Mamba path (new) ----
    def _forward_mamba(self, x, hxs, masks):
        """
        Same contract as _forward_gru:
          - x: (N, Din) or (T*N, Din)
          - hxs: (N, Hstate)
          - masks: (N, 1) or (T*N, 1) (broadcastable)
        """
        # Optional projection into d_model if needed.
        if getattr(self, "mamba_in_proj", None) is not None and x.size(-1) != self._hidden_size:
            x = self.mamba_in_proj(x)

        # single-step: batch == num_envs
        if x.size(0) == hxs.size(0):
            hxs = hxs * masks  # reset where masks==0
            x, hxs = self.mamba.step(x, hxs)
            return x, hxs

        # sequence: x is (T*N, D)
        N = hxs.size(0)
        T = int(x.size(0) / N)

        x = x.view(T, N, x.size(1))
        masks = masks.view(T, N, 1)

        outputs = []
        for t in range(T):
            hxs = hxs * masks[t]  # reset at start of step t
            xt, hxs = self.mamba.step(x[t], hxs)
            outputs.append(xt)

        x_out = torch.stack(outputs, dim=0).view(T * N, -1)
        return x_out, hxs

    def _forward_recurrent(self, x, hxs, masks):
        if not self._recurrent:
            return x, hxs
        if self._recurrent_type == "gru":
            return self._forward_gru(x, hxs, masks)
        if self._recurrent_type == "rnn":
            return self._forward_rnn(x, hxs, masks)
        if self._recurrent_type == "mamba":
            return self._forward_mamba(x, hxs, masks)
        raise RuntimeError(f"Invalid recurrent_type={self._recurrent_type!r}")


class MLPBase(NNBase):
    """
    Multi-Layer Perceptron
    """

    def __init__(
        self,
        num_inputs,
        recurrent=False,
        hidden_size=64,
        recurrent_type="gru",
        mamba_d_state=4,
        mamba_d_conv=4,
        mamba_n_layers=1,
        mamba_dt_min=1e-3,
        mamba_dt_max=1e-1,
    ):
        super(MLPBase, self).__init__(
            recurrent,
            num_inputs,
            hidden_size,
            recurrent_type=recurrent_type,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_n_layers=mamba_n_layers,
            mamba_dt_min=mamba_dt_min,
            mamba_dt_max=mamba_dt_max,
        )

        if recurrent:
            num_inputs = hidden_size

        self.actor = nn.Sequential(
            init_tanh_(nn.Linear(num_inputs, hidden_size)),
            nn.Tanh(),
            init_tanh_(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
        )

        self.critic = nn.Sequential(
            init_tanh_(nn.Linear(num_inputs, hidden_size)),
            nn.Tanh(),
            init_tanh_(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
        )

        self.critic_linear = init_(nn.Linear(hidden_size, 1))

        self.train()

    def forward(self, inputs, rnn_hxs, masks):
        x = inputs

        if self.is_recurrent:
            x, rnn_hxs = self._forward_recurrent(x, rnn_hxs, masks)

        hidden_critic = self.critic(x)
        hidden_actor = self.actor(x)

        return self.critic_linear(hidden_critic), hidden_actor, rnn_hxs


class BasicBlock(nn.Module):
    """
    Residual Network Block
    """

    def __init__(self, n_channels, stride=1):
        super(BasicBlock, self).__init__()

        self.conv1 = Conv2d_tf(n_channels, n_channels, kernel_size=3, stride=1, padding=(1, 1))
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Conv2d_tf(n_channels, n_channels, kernel_size=3, stride=1, padding=(1, 1))
        self.stride = stride

        apply_init_(self.modules())

        self.train()

    def forward(self, x):
        identity = x

        out = self.relu(x)
        out = self.conv1(out)
        out = self.relu(out)
        out = self.conv2(out)

        out += identity
        return out


class ResNetBase(NNBase):
    """
    Residual Network
    """

    def __init__(
        self,
        num_inputs,
        recurrent=False,
        hidden_size=256,
        channels=(16, 32, 32),
        recurrent_type="gru",
        mamba_d_state=4,
        mamba_d_conv=4,
        mamba_n_layers=1,
        mamba_dt_min=1e-3,
        mamba_dt_max=1e-1,
    ):
        # When recurrent, the GRU operates on the post-conv, post-FC feature
        # embedding of size `hidden_size`, not on raw input channels.
        super(ResNetBase, self).__init__(
            recurrent,
            hidden_size,
            hidden_size,
            recurrent_type=recurrent_type,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_n_layers=mamba_n_layers,
            mamba_dt_min=mamba_dt_min,
            mamba_dt_max=mamba_dt_max,
        )

        self.layer1 = self._make_layer(num_inputs, channels[0])
        self.layer2 = self._make_layer(channels[0], channels[1])
        self.layer3 = self._make_layer(channels[1], channels[2])

        self.flatten = Flatten()
        self.relu = nn.ReLU()

        self.fc = init_relu_(nn.Linear(2048, hidden_size))
        self.critic_linear = init_(nn.Linear(hidden_size, 1))

        apply_init_(self.modules())

        self.train()

    def _make_layer(self, in_channels, out_channels, stride=1):
        layers = []

        layers.append(Conv2d_tf(in_channels, out_channels, kernel_size=3, stride=1))
        layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        layers.append(BasicBlock(out_channels))
        layers.append(BasicBlock(out_channels))

        return nn.Sequential(*layers)

    def forward(self, inputs, rnn_hxs, masks):
        x = inputs

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.relu(self.flatten(x))
        x = self.relu(self.fc(x))

        if self.is_recurrent:
            x, rnn_hxs = self._forward_recurrent(x, rnn_hxs, masks)

        return self.critic_linear(x), x, rnn_hxs


class SmallNetBase(NNBase):
    """
    Small convolutional network used for Procgen.
    """

    def __init__(
        self,
        num_inputs,
        recurrent=False,
        hidden_size=256,
        recurrent_type="gru",
        mamba_d_state=4,
        mamba_d_conv=4,
        mamba_n_layers=1,
        mamba_dt_min=1e-3,
        mamba_dt_max=1e-1,
    ):
        # When recurrent, the GRU operates on the post-conv, post-FC feature
        # embedding of size `hidden_size`, not on raw input channels.
        super(SmallNetBase, self).__init__(
            recurrent,
            hidden_size,
            hidden_size,
            recurrent_type=recurrent_type,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_n_layers=mamba_n_layers,
            mamba_dt_min=mamba_dt_min,
            mamba_dt_max=mamba_dt_max,
        )

        # Use `num_inputs` for the first conv in-channel to support arbitrary
        # numbers of input channels (e.g. 3 for RGB).
        self.conv1 = Conv2d_tf(num_inputs, 16, kernel_size=8, stride=4)
        self.conv2 = Conv2d_tf(16, 32, kernel_size=4, stride=2)

        self.flatten = Flatten()
        self.relu = nn.ReLU()

        self.fc = init_relu_(nn.Linear(2048, hidden_size))
        self.critic_linear = init_(nn.Linear(hidden_size, 1))

        apply_init_(self.modules())

        self.train()

    def forward(self, inputs, rnn_hxs, masks):
        x = inputs

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.flatten(x)
        x = self.relu(self.fc(x))

        if self.is_recurrent:
            x, rnn_hxs = self._forward_recurrent(x, rnn_hxs, masks)

        return self.critic_linear(x), x, rnn_hxs


class MinigridPolicy(nn.Module):
    """
    Actor-Critic module
    """

    def __init__(self, obs_shape, num_actions, arch="small", base_kwargs=None):
        super(MinigridPolicy, self).__init__()

        if base_kwargs is None:
            base_kwargs = {}

        final_channels = 32 if arch == "small" else 64

        self.image_conv = nn.Sequential(
            nn.Conv2d(3, 16, (2, 2)),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(16, 32, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(32, final_channels, (2, 2)),
            nn.ReLU(),
        )
        n = obs_shape[-2]
        m = obs_shape[-1]
        self.image_embedding_size = ((n - 1) // 2 - 2) * ((m - 1) // 2 - 2) * final_channels
        self.embedding_size = self.image_embedding_size

        # Define actor's model
        self.actor_base = nn.Sequential(
            init_tanh_(nn.Linear(self.embedding_size, 64)),
            nn.Tanh(),
        )

        # Define critic's model
        self.critic = nn.Sequential(
            init_tanh_(nn.Linear(self.embedding_size, 64)), nn.Tanh(), init_(nn.Linear(64, 1))
        )

        self.dist = Categorical(64, num_actions)

        apply_init_(self.modules())

        self.train()

    @property
    def is_recurrent(self):
        return False

    @property
    def recurrent_hidden_state_size(self):
        """Size of rnn_hx."""
        return 1

    def forward(self, inputs, rnn_hxs, masks):
        raise NotImplementedError

    def act(self, inputs, rnn_hxs, masks, deterministic=False):
        x = inputs
        x = self.image_conv(x)
        x = x.flatten(1, -1)
        actor_features = self.actor_base(x)
        value = self.critic(x)
        dist = self.dist(actor_features)

        if deterministic:
            action = dist.mode()
        else:
            action = dist.sample()

        # action_log_probs = dist.log_probs(action)
        action_log_dist = dist.logits

        return value, action, action_log_dist, rnn_hxs

    def get_value(self, inputs, rnn_hxs, masks):
        x = inputs
        x = self.image_conv(x)
        x = x.flatten(1, -1)
        return self.critic(x)

    def evaluate_actions(self, inputs, rnn_hxs, masks, action):
        x = inputs
        x = self.image_conv(x)
        x = x.flatten(1, -1)
        actor_features = self.actor_base(x)
        value = self.critic(x)
        dist = self.dist(actor_features)

        action_log_probs = dist.log_probs(action)
        dist_entropy = dist.entropy().mean()

        return value, action_log_probs, dist_entropy, rnn_hxs
