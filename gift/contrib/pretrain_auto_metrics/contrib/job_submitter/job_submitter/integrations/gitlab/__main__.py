import argparse

from . import GitLabPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--source-dir", action="store_true")
args = parser.parse_args()
pipeline = GitLabPipeline()
if args.source_dir:
    print(pipeline.source_dir)
else:
    pipeline.collect_artifacts()
