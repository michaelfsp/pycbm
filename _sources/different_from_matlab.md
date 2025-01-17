# Differences from original MATLAB CBM

## New

## Changed
Some subtle differences exist between the original MATLAB implementation of HBI [](https://github.com/payampiray/cbm) and pyCBM:
- number of inits printed on the interpreter during `cbm_lap` is the total number of inits and not just the number of random initializations. Because cbm_lap always runs on initialization with $x_0 = \bar\boldsymbol\theta_k 
