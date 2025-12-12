#!/bin/bash -l

#SBATCH --job-name=evalPytorchSmallGHN	                    # Name for your job
#SBATCH --comment="Evaluating Pytorch For Small GHN"	    # Comment for your job

#SBATCH --account=nlagent		        # Project account to run your job under
#SBATCH --partition=tier3		        # Partition to run your job on

#SBATCH --output=%x_%j.out		        # Output file
#SBATCH --error=%x_%j.err		        # Error file

#SBATCH --mail-user=slack:@btn6364	    # Slack username to notify
#SBATCH --mail-type=END			        # Type of slack notifications to send

#SBATCH --time=2-00:00:00		        # Time limit
#SBATCH --nodes=1			            # How many nodes to run on
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=4
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=30g		        # Memory per CPU

# Evaluating a single model like ResNet-50
export SLURM_TMPDIR="/shared/rc/nlagent/btn6364/data"
python ../eval.py -d imagenet -D $SLURM_TMPDIR --arch resnet50 --ckpt ./checkpoints/resnet50-ghn3init-small-half-classes/checkpoint.pt