"""Unit tests for PCAWG non-TCGA and CCLE OncoTree label mappings."""
from src.extra_cohorts import map_ccle_type, map_pcawg_type


def test_pcawg_mapping_keeps_solid_and_dlbc_only():
    assert map_pcawg_type("Ovary-AdenoCA") == {"OV"}
    assert map_pcawg_type("Panc-AdenoCA") == {"PAAD"}
    assert map_pcawg_type("Kidney-RCC") == {"KIRC", "KIRP", "KICH"}
    assert map_pcawg_type("Liver-HCC") == {"LIHC"}
    assert map_pcawg_type("Biliary-AdenoCA") == {"CHOL"}
    assert map_pcawg_type("Eso-AdenoCA") == {"ESCA"}
    assert map_pcawg_type("Lymph-BNHL", "ML, large B-cell, diffuse") == {"DLBC"}
    assert map_pcawg_type("Lymph-BNHL", "Burkitt lymphoma, NOS") is None
    assert map_pcawg_type("Lymph-CLL") is None


def test_ccle_oncotree_mapping_handles_multi_type_and_excludes_non_tcga():
    assert map_ccle_type("LUAD") == {"LUAD"}
    assert map_ccle_type("COADREAD") == {"COAD", "READ"}
    assert map_ccle_type("PLMESO") == {"MESO"}
    assert map_ccle_type("HGSOC") == {"OV"}
    assert map_ccle_type("DLBCLNOS") == {"DLBC"}
    assert map_ccle_type("SCLC") is None
    assert map_ccle_type("AML") is None
    assert map_ccle_type("NBL") is None
