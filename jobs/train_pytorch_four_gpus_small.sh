#!/bin/bash -l

#SBATCH --job-name=trainPytorchWithSmallGHN	                        # Name for your job
#SBATCH --comment="Training Pytorch with Small GHNInit Job"	        # Comment for your job

#SBATCH --account=nlagent		        # Project account to run your job under
#SBATCH --partition=tier3		        # Partition to run your job on

#SBATCH --output=%x_%j.out		        # Output file
#SBATCH --error=%x_%j.err		        # Error file

#SBATCH --mail-user=slack:@btn6364	    # Slack username to notify
#SBATCH --mail-type=END			        # Type of slack notifications to send

#SBATCH --time=7-00:00:00		        # Time limit
#SBATCH --nodes=1			            # How many nodes to run on
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=4
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=30g		        # Memory per CPU

# Run the command hostname
export SLURM_TMPDIR="/shared/rc/nlagent/btn6364/data2"
export OMP_NUM_THREADS=8
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 ../train_ddp.py -d imagenet -D $SLURM_TMPDIR --arch resnet50 --name resnet50-ghn3init-small-half-resolution -e 50 --wd 1e-3 -b 512 --lr 6e-3 --amp --scheduler cosine --opt lamb -i 160 --grad_clip 0 --label_smooth 0 --bce --timm_aug --ckpt ./checkpoints/ghn3sm8-b3289ac-1111-half-resolution/checkpoint.pt