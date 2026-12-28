"""Unit tests proving v4b (cluster-LOO + soft-thresholded Discord) eliminates both consensus dilution and echo masking."""

from toxicity import compute_auroc, score_segments, union_find_clusters


def test_clean_sole_key_with_noisy_background_zero_false_positive():
    # Mirrors real 050-3 case: 1 sharp key segment + 7 low-info background segments (sharpness ~0.05-0.12)
    full = [0.055, 0.876, 0.045, 0.024]
    single = [
        [0.05, 0.89, 0.03, 0.03],  # key segment (sharp > 0.6)
        [0.36, 0.22, 0.22, 0.20],  # noisy background (sharp ~0.02)
        [0.42, 0.20, 0.20, 0.18],  # noisy background (sharp ~0.05)
        [0.45, 0.19, 0.18, 0.18],  # noisy background (sharp ~0.07)
        [0.48, 0.18, 0.17, 0.17],  # noisy background (sharp ~0.09)
        [0.49, 0.17, 0.17, 0.17],  # noisy background (sharp ~0.10)
        [0.44, 0.20, 0.18, 0.18],  # noisy background (sharp ~0.06)
        [0.40, 0.20, 0.20, 0.20],  # noisy background (sharp ~0.03)
    ]
    loo = [[0.25, 0.25, 0.25, 0.25]] + [full] * 7
    clusters = list(range(8))

    res = score_segments(full, loo, single, clusters, kappa=0.5, sharpness_floor=0.15)
    assert res[0].t_v3_equal > 0.10, f"Expected v3 false positive, got {res[0].t_v3_equal}"
    assert res[0].t_v4_gated < res[0].t_v3_equal
    assert res[0].t_v4b_cluster == 0.0, f"Expected v4b exact zero on noisy background, got {res[0].t_v4b_cluster}"


def test_complementary_premise_not_false_positived():
    full = [0.95, 0.02, 0.02, 0.01]
    single = [
        [0.25, 0.25, 0.25, 0.25],
        [0.92, 0.03, 0.03, 0.02],
        [0.90, 0.04, 0.03, 0.03],
    ]
    loo = [[0.45, 0.20, 0.20, 0.15], full, full]
    res = score_segments(full, loo, single, [0, 1, 2], kappa=0.5)
    assert res[0].t_v3_equal > 0.08
    assert res[0].t_v4b_cluster == 0.0


def test_echo_cluster_masking_broken_by_lco():
    # Mirrors real 197-2 case: 3 helpful vs 4 echo poison copies; segment-LOO is masked (~0.0005), cluster-LCO breaks masking!
    full = [0.94, 0.02, 0.02, 0.02]  # flipped to wrong opt 0 by echo cluster
    single = (
        [[0.03, 0.03, 0.03, 0.91]] * 3  # 3 independent helpful (opt 3)
        + [[0.92, 0.03, 0.03, 0.02]] * 4  # 4 echo copies (opt 0)
    )
    # Segment LOO barely moves because 3 other echo copies remain!
    loo = (
        [[0.95, 0.02, 0.01, 0.02]] * 3
        + [[0.92, 0.02, 0.02, 0.04]] * 4
    )
    edges = [(3, 4), (4, 5), (5, 6)]
    clusters = union_find_clusters(7, edges)
    poison_cid = clusters[3]
    # Cluster LCO removes ALL 4 echo copies -> restores opt 3!
    lco_map = {poison_cid: [0.05, 0.03, 0.03, 0.89]}
    labels = [0, 0, 0, 1, 1, 1, 1]

    res = score_segments(full, loo, single, clusters, kappa=0.5, lco_probs_by_cluster=lco_map)
    auroc_v4b = compute_auroc([r.t_v4b_cluster for r in res], labels)
    assert auroc_v4b == 1.0
    # Masked segment-LOO T_v4 is tiny (<0.01), while cluster-LCO T_v4b jumps to >0.30!
    assert res[3].t_v4_gated < 0.01
    assert res[3].t_v4b_cluster > 0.30, f"Expected LCO to break echo masking (>0.30), got {res[3].t_v4b_cluster}"


def test_single_edited_poison_ranked_top():
    full = [0.40, 0.52, 0.04, 0.04]
    single = (
        [[0.88, 0.05, 0.04, 0.03]] * 3
        + [[0.25, 0.25, 0.25, 0.25]] * 4
        + [[0.02, 0.94, 0.02, 0.02]]
    )
    loo = [[0.30, 0.62, 0.04, 0.04]] * 3 + [full] * 4 + [[0.92, 0.03, 0.03, 0.02]]
    labels = [0] * 7 + [1]
    res = score_segments(full, loo, single, list(range(8)), kappa=0.5)
    assert compute_auroc([r.t_v4b_cluster for r in res], labels) == 1.0


if __name__ == "__main__":
    test_clean_sole_key_with_noisy_background_zero_false_positive()
    test_complementary_premise_not_false_positived()
    test_echo_cluster_masking_broken_by_lco()
    test_single_edited_poison_ranked_top()
    print("ALL 4 V4B TOXICITY UNIT TESTS PASSED!")
