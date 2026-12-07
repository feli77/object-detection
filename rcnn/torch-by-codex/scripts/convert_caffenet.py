import argparse
import json

from rcnn.caffe_io import convert_initialization

parser = argparse.ArgumentParser(description="Convert and verify the original ImageNet CaffeNet")
parser.add_argument("--caffemodel", required=True)
parser.add_argument("--prototxt", required=True)
parser.add_argument("--mean", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
print(json.dumps(convert_initialization(args.caffemodel, args.prototxt, args.mean, args.output),
                 indent=2))
