import os
import numpy as np

def pad_or_chop(arr, required_len):
    """
    Pads with zeros OR chops (truncates) a 2D NumPy array along the 
    feature dimension (axis 1) to match required_len. 
    Both padding and chopping are applied equally to the left and right sides.

    Args:
        arr (np.ndarray): The input array of shape (n, feature_len).
        required_len (int): The desired length for the feature dimension.

    Returns:
        np.ndarray: The modified array of shape (n, required_len).
    """
    
    # Get the current length of the feature dimension (axis 1)
    current_len = arr.shape[1]
    
    # --- 1. Chopping/Truncation Case (If current_len > required_len) ---
    if current_len > required_len:
        print(f"Feature length ({current_len}) is greater than required_len ({required_len}). Chopping equally from both sides.")
        
        # Calculate the total amount to remove
        total_remove = current_len - required_len
        
        # Calculate features to remove from the start and end
        remove_start = total_remove // 2  # Integer division for the start
        remove_end = total_remove - remove_start # Remaining for the end
        
        # Calculate the starting and ending index for the slice
        start_index = remove_start
        # The slice will go up to current_len - remove_end
        end_index = current_len - remove_end 
        
        # Truncate the array using slicing
        # The slice [:, start_index:end_index] selects all rows and the desired central columns
        chopped_arr = arr[:, start_index:end_index]
        
        print(f"Chopped array from shape {arr.shape} to shape {chopped_arr.shape}")
        return chopped_arr

    # --- 2. Padding Case (If current_len < required_len) ---
    elif current_len < required_len:
        print(f"Feature length ({current_len}) is less than required_len ({required_len}). Padding equally on both sides.")
        
        total_padding = required_len - current_len
        
        # Split padding equally on both sides (as requested)
        padding_left = total_padding // 2
        padding_right = total_padding - padding_left 
        
        # Padding is only applied to the feature dimension (axis 1)
        padding_widths = ((0, 0), (padding_left, padding_right))
        
        padded_arr = np.pad(
            arr, 
            pad_width=padding_widths, 
            mode='constant', 
            constant_values=0
        )
        
        print(f"Padded array from shape {arr.shape} to shape {padded_arr.shape}")
        return padded_arr

    # --- 3. Match Case (If current_len == required_len) ---
    else:
        print(f"Feature length ({current_len}) already matches required_len ({required_len}).")
        return arr


def prepare_experiment_dir(base_dir: str, exp_name: str):
    """
    Ensure a unique experiment directory inside `base_dir`.

    If `<base_dir>/<exp_name>` exists, append an integer suffix
    (exp_name1, exp_name2, ...) until a non-existing directory is found.
    The directory is created and the final name + full path are returned.

    Returns
    -------
    final_exp_name : str
        Possibly updated experiment name (with numeric suffix).
    exp_dir : str
        Absolute path to the created experiment directory.
    """
    # Make sure base_dir exists
    os.makedirs(base_dir, exist_ok=True)

    final_exp_name = exp_name
    i = 0

    while True:
        exp_dir = os.path.join(base_dir, final_exp_name)
        if not os.path.exists(exp_dir):
            os.makedirs(exp_dir)
            break
        i += 1
        final_exp_name = f"{exp_name}{i}"

    return final_exp_name, exp_dir

