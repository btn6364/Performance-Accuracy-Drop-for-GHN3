#!/bin/bash -l

#SBATCH --job-name=trainGHNLarge		                                # Name for your job
#SBATCH --comment="Training Large GHN Model Job using 4GPUs"	        # Comment for your job

#SBATCH --account=nlagent		        # Project account to run your job under
#SBATCH --partition=tier3		        # Partition to run your job on

#SBATCH --output=%x_%j.out		        # Output file
#SBATCH --error=%x_%j.err		        # Error file

#SBATCH --mail-user=slack:@btn6364	    # Slack username to notify
#SBATCH --mail-type=END			        # Type of slack notifications to send

#SBATCH --time=10-00:00:00		        # Time limit
#SBATCH --nodes=1			            # How many nodes to run on
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=4
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=30g		        # Memory per CPU

# Run the command hostname
export SLURM_TMPDIR="/shared/rc/nlagent/btn6364/data2"
export OMP_NUM_THREADS=8
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 ../train_ghn_ddp.py -d imagenet -D $SLURM_TMPDIR -n -v 50 --ln -e 20 --opt adamw --lr 4e-4 --wd 1e-2 -b 128 --amp -m 8 --name ghn3lm8 --hid 64 --scheduler cosine-warmup