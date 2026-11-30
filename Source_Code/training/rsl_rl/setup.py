from setuptools import setup, find_packages

setup(name='rsl_rl',
      version='1.0.2',
      author='QRC Authors',
      license="MIT",
      packages=find_packages(),
      description='Fast and simple RL algorithms implemented in pytorch, with hybrid internal model',
      python_requires='>=3.7.16',
      install_requires=[
            "torch>=1.4.0",
            "torchvision>=0.5.0",
            "numpy>=1.16.4"
      ],
      )
