"""Build the separate full-style offline Kaggle notebook."""

from .package_kaggle import build_notebook


if __name__ == "__main__":
    build_notebook(full_style=True)
