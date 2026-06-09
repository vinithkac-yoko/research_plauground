import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class EpisodeBuffer:
    """Single robot episode: sequence of (image, language, action) tuples."""

    def __init__(self, images: np.ndarray, language: str, actions: np.ndarray,
                 states: Optional[np.ndarray] = None):
        self.images = images      # (T, H, W, C) uint8
        self.language = language
        self.actions = actions    # (T, A) float32
        self.states = states      # (T, S) float32 or None

    def __len__(self) -> int:
        return len(self.actions)


class VLADataset(Dataset):
    """PyTorch dataset for Vision-Language-Action models.

    Supports HDF5 episodes, image-folder episodes, and synthetic data
    generation for out-of-the-box testing.
    """

    def __init__(self, root: str, split: str = "train",
                 transform=None, action_dim: int = 7,
                 obs_horizon: int = 1, pred_horizon: int = 1):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon

        self._episodes: list[EpisodeBuffer] = []
        self._samples: list[tuple[int, int]] = []  # (episode_idx, timestep)

        self._load_or_generate()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_or_generate(self) -> None:
        manifest = self.root / f"{self.split}_manifest.json"
        if manifest.exists():
            self._load_from_manifest(manifest)
        else:
            self._generate_synthetic_data()

    def _load_from_manifest(self, manifest_path: Path) -> None:
        with open(manifest_path) as f:
            manifest = json.load(f)
        for ep_info in manifest["episodes"]:
            ep = self._load_episode(ep_info)
            if ep is not None:
                self._add_episode(ep)

    def _load_episode(self, ep_info: dict) -> Optional[EpisodeBuffer]:
        if ep_info.get("format") == "hdf5":
            return self._load_hdf5_episode(ep_info["path"])
        return self._load_folder_episode(ep_info)

    def _load_hdf5_episode(self, path: str) -> EpisodeBuffer:
        import h5py
        with h5py.File(path, "r") as f:
            images = f["observations/images/top"][:]
            actions = f["actions"][:].astype(np.float32)
            states = f["observations/qpos"][:].astype(np.float32)
            language = str(f.attrs.get("language", "perform the task"))
        return EpisodeBuffer(images, language, actions, states)

    def _load_folder_episode(self, ep_info: dict) -> Optional[EpisodeBuffer]:
        ep_dir = self.root / ep_info["path"]
        if not ep_dir.exists():
            return None
        imgs = sorted(ep_dir.glob("*.jpg")) + sorted(ep_dir.glob("*.png"))
        images = np.stack([np.array(Image.open(f).resize((224, 224))) for f in imgs])
        actions = np.load(ep_dir / "actions.npy").astype(np.float32)
        language = ep_info.get("language", "perform the task")
        return EpisodeBuffer(images, language, actions)

    # ------------------------------------------------------------------
    # Synthetic data generation
    # ------------------------------------------------------------------

    def _generate_synthetic_data(self) -> None:
        n_episodes = 200 if self.split == "train" else 40
        np.random.seed(42 if self.split == "train" else 99)

        instructions = [
            "pick up the red cube",
            "place the block on the table",
            "push the object to the left",
            "grasp and lift the item",
            "move the robot arm to the target",
        ]

        for i in range(n_episodes):
            T = np.random.randint(30, 60)
            # Smooth per-dimension sinusoidal actions + noise
            t_vals = np.linspace(0, 2 * np.pi, T)
            actions = np.stack([
                np.sin(t_vals + j * 0.5) * 0.5 + np.random.randn(T) * 0.05
                for j in range(self.action_dim)
            ], axis=1).astype(np.float32)
            actions = np.clip(actions, -1, 1)

            # Simple gradient images (fast to generate)
            images = self._make_gradient_images(T, i)
            states = np.random.randn(T, self.action_dim).astype(np.float32)
            language = instructions[i % len(instructions)]
            self._add_episode(EpisodeBuffer(images, language, actions, states))

    @staticmethod
    def _make_gradient_images(T: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        base = rng.integers(0, 200, (3,), dtype=np.uint8)
        imgs = []
        for t in range(T):
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            for c in range(3):
                val = int(base[c]) + t * 2
                img[:, :, c] = min(val, 255)
            imgs.append(img)
        return np.stack(imgs)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def _add_episode(self, episode: EpisodeBuffer) -> None:
        ep_idx = len(self._episodes)
        self._episodes.append(episode)
        for t in range(len(episode) - self.pred_horizon):
            self._samples.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict:
        ep_idx, t = self._samples[idx]
        episode = self._episodes[ep_idx]

        # Build observation window (obs_horizon frames)
        image = self._get_image_window(episode, t)

        # Action prediction window
        actions = torch.tensor(
            episode.actions[t:t + self.pred_horizon], dtype=torch.float32
        )

        state = (
            torch.tensor(episode.states[t], dtype=torch.float32)
            if episode.states is not None
            else torch.zeros(self.action_dim)
        )

        return {
            "image": image,
            "language": episode.language,
            "actions": actions,
            "state": state,
            "episode_idx": ep_idx,
            "timestep": t,
        }

    def _get_image_window(self, episode: EpisodeBuffer, t: int) -> torch.Tensor:
        obs_start = max(0, t - self.obs_horizon + 1)
        frames = []
        for ot in range(obs_start, t + 1):
            img = Image.fromarray(episode.images[ot])
            if self.transform:
                frames.append(self.transform(img))
            else:
                arr = np.array(img.resize((224, 224))).astype(np.float32) / 255.0
                frames.append(torch.tensor(arr).permute(2, 0, 1))
        # Pad at the front if shorter than obs_horizon
        while len(frames) < self.obs_horizon:
            frames.insert(0, frames[0])
        stacked = torch.stack(frames)  # (obs_horizon, C, H, W)
        return stacked[0] if self.obs_horizon == 1 else stacked

    # ------------------------------------------------------------------
    # Stats helpers
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        lengths = [len(ep) for ep in self._episodes]
        all_actions = np.concatenate([ep.actions for ep in self._episodes], axis=0)
        return {
            "num_episodes": len(self._episodes),
            "num_samples": len(self._samples),
            "episode_lengths": lengths,
            "action_mean": all_actions.mean(axis=0).tolist(),
            "action_std": all_actions.std(axis=0).tolist(),
            "action_min": all_actions.min(axis=0).tolist(),
            "action_max": all_actions.max(axis=0).tolist(),
            "instructions": list({ep.language for ep in self._episodes}),
        }

    def get_episode(self, idx: int) -> EpisodeBuffer:
        return self._episodes[idx]
