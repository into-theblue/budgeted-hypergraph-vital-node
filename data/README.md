# Data preparation

This repository does not include the original large hypergraph data files.

To run the code, place the required dataset files in this directory.

Expected datasets include:

- `mag-geology`
- `mag-history`
- `dblp`
- `amazon`
- `stack-overflow`

The original project uses serialized hypergraph files such as:

- `mag-geology.pickle`
- `mag-history.pickle`
- `dblp.pickle`
- `amazon.pickle`
- `stack-overflow.pickle`

Please make sure the filenames match the names expected by the code in `hypergraph.py`.

If you plan to make the repository fully reproducible, you can later add:

- dataset download links
- preprocessing instructions
- checksums or file sizes

