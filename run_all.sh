#!/bin/bash
# Rebuilds every number and figure. Needs git, about 4 GB of disk and 8 GB of memory.
set -e
mkdir -p archives
get(){ [ -d archives/$1 ] || git clone https://github.com/$2 archives/$1; git -C archives/$1 checkout -q $3; }
get lean leanprover-community/archive 4a4a212b
get rust rust-lang/zulip_archive f9d345fb
get bca bytecodealliance/zulip-archive 4b5de2e8
python3 extract.py archives
python3 prep.py
python3 e1.py rust bca lean
python3 e3.py rust 100; python3 e3.py bca 200; python3 e3.py lean 240
for c in rust bca lean; do python3 e4.py $c; python3 e4b.py $c; python3 e5.py $c; done
python3 sim.py; python3 pred.py; python3 build.py
