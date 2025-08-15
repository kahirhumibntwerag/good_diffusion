module purge
module load Stages/2024 
module load GCC OpenMPI 
# Some base modules commonly used in AI
module load CUDA
# module load PyTorch/2.1.0-CUDA-12-ALPHA

module load mpi4py numba tqdm matplotlib IPython SciPy-Stack bokeh git imageio


# ML Frameworks
module load scikit-learn 
# module load  PyTorch scikit-learn torchvision PyTorch-Geometric Arrow
module load Ninja

module load OpenJPEG
module load scikit-image
# module load tensorboard
