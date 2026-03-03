from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import json
import argparse
import re

# --- Load configuration files (no changes here) ---
with open("./utils/nam2parameters.json", "r") as f:
    name2params = json.load(f)
with open("./utils/name2k.json", "r") as f:
    name2k = json.load(f)
with open("./utils/name2color.json", "r") as f:
    name2color = json.load(f)
with open("./utils/name2marker.json", "r") as f:
    name2marker = json.load(f)
with open("./utils/name2t.json", "r") as f:
    name2t = json.load(f)
with open("./utils/ignores.json", "r") as f:
    ignores = json.load(f)
    

def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Plot Acc vs Number of Parameters for two datasets")
    parser.add_argument("--data_path_full", type=str, required=True, help="Path to the CSV for the full training dataset.")
    parser.add_argument("--data_path_2_5", type=str, required=True, help="Path to the CSV for the 2/5 training dataset.")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save the combined plot.")
    return parser.parse_args()


def extract_sort_key(name):
    name_lower = name.lower()

    # LR[K=...] descending  <-- move LR before MLconv
    if name_lower.startswith('lr[') and 'lr-mtl' not in name_lower:
        k_match = re.search(r'K=(\d+)', name)
        if k_match:
            return (0, -int(k_match.group(1)))  # negative for descending

    # MLconv[R=...] descending
    elif 'mlconv' in name_lower:
        r_match = re.search(r'R=(\d+)', name)
        if r_match:
            return (1, -int(r_match.group(1)))  # negative for descending

    # MTL[T=...] ascending
    elif 'mtl' in name_lower and 'lr-mtl' not in name_lower:
        t_match = re.search(r'T=(\d+)', name)
        if t_match:
            return (2, int(t_match.group(1)))

    # LR-MTL[T=...] ascending
    elif 'lr-mtl' in name_lower or 'lrmtl' in name_lower:
        t_match = re.search(r'T=(\d+)', name)
        if t_match:
            return (3, int(t_match.group(1)))

    # fallback: sort lexicographically
    return (4, name)



def read_data_from_file(file_path):
    df = pd.read_csv(file_path)
    acc_param_dict = {}
    for _, row in df.iterrows():
        name = row["Name"].strip()
        if name not in name2params or name in ignores:
            print("Skipping {}".format(name))
            continue
        acc_value = str(row["best_val_accuracy"]).replace('"','').strip()
        acc_param_dict[name] = {
            "param": name2params[name],
            "acc": float(acc_value)
        }
    return dict(sorted(acc_param_dict.items(), key=lambda item: extract_sort_key(item[0])))

def plot_combined_charts(acc_param_dict_full, acc_param_dict_2_5, y_label, saving_path):
    """Plots two charts in one figure with a common legend (3 columns) and baseline annotation."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=False)
    
    scatter_to_name_map = {}
    legend_handles_for_sorting = []

    plot_configs = [
        (acc_param_dict_full, '(a) Full training data'),
        (acc_param_dict_2_5, '(b) 2/5 training data')
    ]

    for i, (data_dict, title) in enumerate(plot_configs):
        ax = axes[i]
        is_first_plot = (i == 0)
        
        for name, values in data_dict.items():
            model = name.split("[")[0] if '[' in name else name.split("-")[0]

            # Config text for lambda
            if '[' in name:
                config_text = re.search(r'\[(.*?)\]', name).group(1)
                config_text = config_text.replace('lambda', r' $\lambda$')
                config = f'[{config_text}]'
            else:
                config = ""
            
            percentage = f"({round(name2k[name]*100, 2)}%)" if "[" in name else ""
            if "lr-mtl" in model.lower():
                if i == 0:
                    name_full = name
                    name_25 = name+'-25'
                else:
                    name_full = name.replace("-25","")
                    name_25 = name
                percentage = f"({round(name2k[name_full]*100, 2)}% / {round(name2k[name_25]*100, 2)}%)"
                
            label = f"{model} {config} {percentage}"

            sc = ax.scatter(values['param'] / 1e7, values['acc'],
                            marker=name2marker[name],
                            color=name2color[name],
                            s=100,
                            label=label)

            # Save for legend sorting, but skip ResNet101
            if is_first_plot and model.lower() != 'resnet101':
                legend_handles_for_sorting.append(sc)
                scatter_to_name_map[sc] = name

            # Annotate ResNet101 baseline
            if model.lower() == 'resnet101':
                if title == '(a) Full training data':
                    ax.text(values['param'] / 1e7, values['acc'] + 0.1, "ResNet101", fontsize=8,
                        ha='center', va='bottom', fontweight='bold')
                else:
                    ax.text(values['param'] / 1e7, values['acc'] - 0.2, "ResNet101", fontsize=8,
                        ha='center', va='bottom', fontweight='bold')

        # Subplot formatting
        ax.set_xlabel(f'Number of parameters ($x10^{7}$)', fontsize=10)
        ax.set_title(title, fontsize=10)

        if is_first_plot:
            ax.set_ylim(86, 87.65)
            ax.set_yticks(np.arange(86, 87.65, 0.25))
        else:
            ax.set_ylim(79, 81.6)
            ax.set_yticks(np.arange(79, 81.6, 0.25))

        x_ticks = [1.5, 2, 2.5, 3, 3.5, 4, 4.5]
        # x_ticks = [3, 3.5, 4, 4.5]
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(t) for t in x_ticks])

        grid_color = 'grey'
        ax.grid(True, which='both', axis='both', linestyle='--', color=grid_color, alpha=0.7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color(grid_color)
        ax.spines['bottom'].set_color(grid_color)

    axes[0].set_ylabel(y_label, fontsize=10)

    # --- Legend logic ---
    handles_mlconv_lr, handles_mtl, handles_lrmtl = [], [], []

    for sc in legend_handles_for_sorting:
        name = scatter_to_name_map[sc]
        lower_model = name.split("[")[0].lower() if '[' in name else name.split("-")[0].lower()

        if 'mlconv' in lower_model or (lower_model.startswith('lr') and 'lr-mtl' not in lower_model):
            handles_mlconv_lr.append(sc)
        elif 'mtl' in lower_model and 'lr-mtl' not in lower_model:
            handles_mtl.append(sc)
        elif 'lr-mtl' in lower_model or 'lrmtl' in lower_model:
            handles_lrmtl.append(sc)
        else:  # fallback, should not occur
            handles_mlconv_lr.append(sc)

    # Sort each group according to the same rules as before
    handles_mlconv_lr = sorted(handles_mlconv_lr, key=lambda h: extract_sort_key(scatter_to_name_map[h]))
    handles_mtl = sorted(handles_mtl, key=lambda h: extract_sort_key(scatter_to_name_map[h]))
    handles_lrmtl = sorted(handles_lrmtl, key=lambda h: extract_sort_key(scatter_to_name_map[h]))

    # Pad each group to multiple of 3 for 3-column legend
    import matplotlib.patches as mpatches
    def pad_handles(handles, ncol=3):
        if len(handles) % ncol != 0:
            num_to_add = ncol - (len(handles) % ncol)
            for _ in range(num_to_add):
                handles.append(mpatches.Patch(color='none', label=''))
        return handles

    handles_mlconv_lr = pad_handles(handles_mlconv_lr)
    handles_mtl = pad_handles(handles_mtl)
    handles_lrmtl = pad_handles(handles_lrmtl)

    # Combine in 3-column order: MLconv+LR | MTL | LR-MTL
    final_handles = handles_mlconv_lr + handles_mtl + handles_lrmtl
    final_labels = [h.get_label() for h in final_handles]

    fig.legend(handles=final_handles, labels=final_labels,
               loc='lower center', bbox_to_anchor=(0.5, -0.17),
               ncol=3, fontsize=10, frameon=True, columnspacing=1.5, handletextpad=0.5)

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.3)
    fig.savefig(saving_path, dpi=1000, bbox_inches='tight', pad_inches=0.01)
    print(f"Combined plot saved to {saving_path}")


if __name__ == '__main__':
    args = parse_args()
    
    acc_param_full = read_data_from_file(args.data_path_full)
    acc_param_2_5 = read_data_from_file(args.data_path_2_5)
    
    y_axis_label = "Validation accuracy (%)"
    
    plot_combined_charts(acc_param_full, acc_param_2_5, y_label=y_axis_label, saving_path=args.save_path)