#!/usr/bin/env python3
from _inference import parser,run
if __name__=='__main__':run(parser(benchmark=True).parse_args())
