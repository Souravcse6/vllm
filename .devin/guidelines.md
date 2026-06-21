# Project Guidelines for Devin

## Tech Stack
- Python 3.9+
- PyTorch
- CUDA/ROCm for GPU acceleration
- FastAPI for API server

## Conventions
- Follow PEP 8 style guide
- Use type hints for all function signatures
- Use yapf for formatting
- Run pre-commit hooks before committing

## How to Build
pip install -e .

## How to Test
pytest tests/ -x -v

## How to Lint
pre-commit run --all-files

## Key Directories
- vllm/ — main source code
- tests/ — test suite
- benchmarks/ — performance benchmarks
- docs/ — documentation
- csrc/ — C++/CUDA kernel source
