import os
import torch
import torch.distributed as dist
import numpy as np
from PIL import Image
from omegaconf import OmegaConf

from model.IDM.utils.util import instantiate_from_config


def setup_ddp():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])

        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")

        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo",
                                init_method="env://")
        print(f"Initialized DDP: Rank {rank}/{world_size}, Local Rank {local_rank}, Device {device}")
        return rank, world_size, device
    else:
        print("Not running in DDP mode. Falling back to single process.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    rank, world_size, device = setup_ddp()

    try:
        DiffTSR_yaml_config = './model/DiffTSR_config.yaml'
        DiffTSR_ckpt_config = './ckpt/DiffTSR.ckpt'
        DiffTSR_config = OmegaConf.load(DiffTSR_yaml_config)

        # Inject device into the configuration for DiffTSR_pipline
        # We need to construct the config dict manually because instantiate_from_config
        # takes a dict (or OmegaConf object acting as one) and passes its 'params' as kwargs.

        # Get the target class string
        target = DiffTSR_config.model.target
        # Get the params as a container (dict)
        params = OmegaConf.to_container(DiffTSR_config.model.params, resolve=True)
        # Inject device
        params['device'] = device

        # Create a new config object for instantiation
        model_config = {
            "target": target,
            "params": params
        }

        # Instantiate model
        DiffTSR_model = instantiate_from_config(model_config)

        # Load model weights
        if os.path.exists(DiffTSR_ckpt_config):
             DiffTSR_model.load_model(DiffTSR_ckpt_config)
        else:
             print(f"Warning: Checkpoint {DiffTSR_ckpt_config} not found. Running with random initialization (for testing purposes).")

        input_lr_path = './testset/0_lr_synth/'
        sr_save_path = './testset/0_sr_synth/'

        # Ensure save path exists (only rank 0 needs to do this usually, but it's safe if all do or we wait)
        if rank == 0:
            os.makedirs(sr_save_path, exist_ok=True)

        if dist.is_initialized():
             dist.barrier() # Wait for dir creation

        if os.path.exists(input_lr_path):
            all_files = sorted(os.listdir(input_lr_path))

            # Partition files
            local_files = all_files[rank::world_size]

            print(f"Rank {rank}: Processing {len(local_files)} images out of {len(all_files)}")

            for file_name in local_files:
                input_image = os.path.join(input_lr_path, file_name)
                save_path = os.path.join(sr_save_path, file_name)

                try:
                    lq_image_pil = Image.open(input_image).convert('RGB')
                    lq_image_pil = lq_image_pil.resize((512, 128))

                    # Start sampling!
                    sr_output = DiffTSR_model.DiffTSR_sample(lq_image_pil)
                    # Save sr image!
                    sr_image_pil = Image.fromarray(sr_output, 'RGB')
                    sr_image_pil.save(save_path)
                    print(f"Rank {rank}: Saved {file_name}")
                except Exception as e:
                    print(f"Rank {rank}: Error processing {file_name}: {e}")
        else:
            print(f"Rank {rank}: Input path {input_lr_path} does not exist.")

    finally:
        cleanup_ddp()
