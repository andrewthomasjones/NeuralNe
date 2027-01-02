# neuralne

> **AI-written draft, awaiting review.**

Neural posterior estimation of effective population size (Ne) from genepop files.

This is the Python package behind the [NeuralNe](https://github.com/andrewthomasjones/NeuralNe)
R package. It can also be used on its own from Python.

**Status:** an early pre-release, for trying out. Results and names can still change, so don't rely
on it for published work yet.

## Install

```bash
pip install neuralne
```

It needs Python 3.11 or later, and brings PyTorch with it, which no longer supports Macs with Intel
processors.

## Use

```python
import neuralne

# Simulated data to try: 30 individuals from a population of 100, at 500 SNPs
simulated = neuralne.simulate_pop(ne=100, sample_size=30, n_loci=500)
simulated.write_genepop("example.gen")

# Fits an NPE model that suits the data, for at most 10 minutes, then estimates Ne
(result,) = neuralne.estimate_ne("example.gen", max_time=600)
print(result.estimate, result.intervals)
```

This works as it is in a Python session or a notebook. In a script, put the calls under
`if __name__ == "__main__":`, as the simulations run in processes of their own.

The same from the command line:

```bash
neuralne estimate example.gen --max-time 600
```

A fitted model is kept, and used again for data and settings that it suits. `help(neuralne.estimate_ne)`
describes every setting.
