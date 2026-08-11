import argparse
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from safetensors.torch import load_file

EXPERT_NAMES = ["composition", "lighting", "technical"]

def get_principal_singular_vector(lora_A, lora_B):
    """
    Computes the delta weight and extracts the principal left singular vector.
    Calculations are done in float32 for SVD numerical stability.
    """
    # Cast to float32 for stable SVD computation
    A = lora_A.float()
    B = lora_B.float()

    # Reconstruct the Delta Weight matrix: ΔW = B @ A
    delta_w = B @ A

    # Perform SVD and keep the principal output singular vector
    # (the one associated with the largest singular value)
    U, _, _ = torch.linalg.svd(delta_w, full_matrices=False)
    return U[:, 0]

def load_adapter_weights(adapter_path):
    """Loads adapter weights directly from safetensors or bin files."""
    safetensors_path = os.path.join(adapter_path, "adapter_model.safetensors")
    bin_path = os.path.join(adapter_path, "adapter_model.bin")

    if os.path.exists(safetensors_path):
        return load_file(safetensors_path)
    elif os.path.exists(bin_path):
        return torch.load(bin_path, map_location="cpu")
    else:
        raise FileNotFoundError(f"Could not find adapter weights in {adapter_path}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate LoRA Feature Disentanglement via SVD")
    parser.add_argument("--checkpoint_dir", type=str, default="output/no_shared_expert",
                        help="Folder containing the expert adapters")
    parser.add_argument("--shared_path", type=str, default="output/v1.0/qwen3_vl_lora_shared",
                        help="Path to the shared adapter")
    args = parser.parse_args()

    # ==========================================
    # 1. ADAPTER LOADING (Weights Only)
    # ==========================================
    print("--- Loading Adapter Weights ---")

    adapter_paths = {"shared": args.shared_path}
    for name in EXPERT_NAMES:
        adapter_paths[name] = os.path.join(args.checkpoint_dir, f"qwen3_vl_lora_{name}")

    loaded_weights = {}
    for name, path in adapter_paths.items():
        print(f"   - Loading {name} weights...")
        try:
            loaded_weights[name] = load_adapter_weights(path)
            print(f"   {name} loaded successfully")
        except Exception as e:
            print(f"   Could not load {name}: {e}")

    if len(loaded_weights) < 2:
        print("Need at least 2 adapters to compare disentanglement. Exiting.")
        return

    # ==========================================
    # 2. EXTRACT LAYER MODULES
    # ==========================================
    print("\n--- Mapping Target Modules ---")

    # Find all common linear layers that have LoRA applied (e.g. q_proj, v_proj)
    # We use the first adapter that loaded as the reference map
    expert_names = list(loaded_weights.keys())
    reference_keys = loaded_weights[expert_names[0]].keys()

    # Group A and B matrices by their base layer name
    # Example base_layer: "base_model.model.model.layers.0.self_attn.q_proj"
    target_modules = set()
    for key in reference_keys:
        if "lora_A" in key or "lora_B" in key:
            base_layer = key.replace(".lora_A.weight", "").replace(".lora_B.weight", "")
            target_modules.add(base_layer)

    print(f"   Found {len(target_modules)} target modules with LoRA weights.")

    # ==========================================
    # 3. SVD & COSINE SIMILARITY LOOP
    # ==========================================
    print("\n--- Calculating Feature Disentanglement ---")

    # Initialize dictionary to store accumulated similarities
    pair_similarities = {f"{expert_names[i]} vs {expert_names[j]}": []
                         for i in range(len(expert_names))
                         for j in range(i + 1, len(expert_names))}

    for module in tqdm(target_modules, desc="Processing Layers"):
        module_principal_vectors = {}

        # 1. Compute principal vectors for this specific module across all experts
        for name in expert_names:
            weight_dict = loaded_weights[name]
            key_A = f"{module}.lora_A.weight"
            key_B = f"{module}.lora_B.weight"

            if key_A in weight_dict and key_B in weight_dict:
                module_principal_vectors[name] = get_principal_singular_vector(
                    weight_dict[key_A], weight_dict[key_B]
                )

        # 2. Compute pairwise cosine similarity for this module
        for i in range(len(expert_names)):
            for j in range(i + 1, len(expert_names)):
                name1, name2 = expert_names[i], expert_names[j]

                if name1 in module_principal_vectors and name2 in module_principal_vectors:
                    u1 = module_principal_vectors[name1]
                    u2 = module_principal_vectors[name2]

                    # Calculate absolute cosine similarity
                    sim = torch.abs(F.cosine_similarity(u1, u2, dim=0)).item()
                    pair_similarities[f"{name1} vs {name2}"].append(sim)

    # ==========================================
    # 4. AGGREGATE AND DISPLAY RESULTS
    # ==========================================
    print("\n--- Disentanglement Results (Mean Absolute Cosine Similarity) ---")
    print("Note: Closer to 0.0 means highly disentangled/orthogonal. Closer to 1.0 means highly entangled.\n")

    for pair, sim_list in pair_similarities.items():
        if not sim_list:
            continue

        mean_sim = sum(sim_list) / len(sim_list)

        # Simple visual bar for the terminal
        bar_length = 20
        fill_length = int(mean_sim * bar_length)
        bar = "█" * fill_length + "░" * (bar_length - fill_length)

        print(f" {pair.ljust(25)} | {mean_sim:.4f} | {bar}")

if __name__ == "__main__":
    main()
