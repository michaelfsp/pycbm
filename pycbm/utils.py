import os
import pathlib

import numpy as np


def cbm_check_input(mu, hfunc, data, fname=None):
    """
    Check if the model function can be evaluated at the mean for each data sample.

    Parameters:
    - mu: numpy array representing the mean.
    - hfunc: The model function handle, which should accept mu and a single data sample.
    - data: A list of data samples.
    - fname: Optional filename to attempt writing to as an additional check.

    Returns:
    - ok: Boolean indicating whether all checks passed.
    """
    N = len(data)
    fcheck = np.zeros(N)

    # Evaluate the model function for each data sample
    for s in range(N):
        try:
            fcheck[s] = hfunc(mu, data[s])
        except Exception as e:
            print(f"Error evaluating model function for sample {s}: {e}")
            return False

    # Check if evaluations are finite and real
    evaluations_ok = np.all(np.isfinite(fcheck))

    # Optionally attempt to write to a file
    if fname:
        try:
            with open(fname, "w") as f:
                f.write("checking inputs...")
            os.remove(fname)  # Clean up by removing the file
            file_ok = True
        except Exception as e:
            print(f"Error writing to file {fname}: {e}")
            file_ok = False
    else:
        file_ok = True  # If no filename is provided, consider this check passed

    # Final check combining all conditions
    ok = evaluations_ok and isinstance(data, list) and len(data) == N and file_ok
    # breakpoint()
    return ok


def validate_fname(arg):
    """
    Validate filename for saving outputs.

    :param arg: The filename to validate.
    :return: The validated filename or None if invalid.
    """
    if not arg:
        return True
    try:
        fpath = pathlib.Path(arg)
        fdir = fpath.parent
        fext = fpath.suffix
        if os.path.isdir(fdir) and fext == ".pickle":
            return True
        else:
            print(f"Warning: Invalid directory or file extension for '{arg}'.")
            return False
    except Exception as e:
        print(f"Warning: {str(e)}")
        return False


def validate_flog(arg):
    """
    Validate log file configuration.

    :param arg: The log file configuration to validate.
    :return: The validated log file configuration.
    """
    if arg == False:
        return arg
    elif isinstance(arg, str):
        fpath = pathlib.Path(arg)
        fdir = fpath.parent

        if os.path.isdir(fdir) or fdir == ".":
            return arg
        else:
            raise Exception(f"Invalid directory for flog {arg}")
    else:
        raise Exception(f"Invalid flog {arg}")


def valid_range(d, arg):
    """
    Validate the 'range' configuration parameter.
    """
    try:
        return len(arg) == 2 and (len(arg[0]) == d or len(arg[0]) == 1)
    except (TypeError, IndexError):
        return False


def logging(verbose, fid, message):
    if verbose:
        print(message, end="\n")
    if fid:
        fid.write(message)


def save_cbm_to_file(cbm, fname):
    import pickle

    try:
        with open(fname, "wb") as f:
            pickle.dump(cbm, f)
    except Exception as e:
        raise IOError(f"Failed to save cbm to file '{fname}': {e}")
