### The twelve largest extraction templates: groups of diseases with identical gene sets (69 templates in total)

| Shared word | Share of names with word | Diseases | Genes (identical set) | Examples |
|---|---|---|---|---|
| OF | 100% | 476 | 249 | 'Bulging' Of The Costochondral Junction; Abnormality Of Aortic Arch |
| SYNDROME | 100% | 428 | 801 | 3C Syndrome; Aarskog Syndrome |
| DISEASE | 100% | 115 | 290 | Addison Disease; Airway Disease |
| CELL | 100% | 92 | 62 | Acinar Cell Carcinoma; Basal Cell Cancer |
| SYNDROME | 100% | 71 | 102 | Acth Syndrome, Ectopic; Alport Syndrome, Autosomal Dominant |
| AUTOSOMAL | 100% | 67 | 334 | Bestrophinopathy, Autosomal Recessive; Cataract, Autosomal Dominant |
| DEFICIENCY | 100% | 62 | 439 | 11-Beta-Hydroxylase Deficiency; 5-Oxoprolinase Deficiency |
| DYSPLASIA | 100% | 51 | 154 | Acrocapitofemoral Dysplasia; Acromicric Dysplasia |
| DISORDER | 100% | 49 | 117 | Amnestic Disorder; Ataxia-Telangiectasia-Like Disorder |
| DISEASE | 100% | 48 | 51 | Alzheimer Disease, Early Onset; Alzheimer Disease, Late Onset |
| TYPE | 100% | 48 | 339 | Abnormal Type Ii Collagen; Achondrogenesis Type 2 |
| AND | 100% | 43 | 321 | Acute And Chronic Colitis; Adenomas And Adenocarcinomas |

### Face validity: canonical single-gene disorders in the network

| Disease | Expected gene | In dataset | Genes linked | Expected gene linked | Identical twins |
|---|---|---|---|---|---|
| Pulmonary Cystic Fibrosis | CFTR | yes | 16 | yes | 9 |
| Huntington Disease | HTT | yes | 290 | yes | 114 |
| Marfan Syndrome | FBN1 | yes | 801 | yes | 427 |
| Muscular Dystrophy, Duchenne | DMD | yes | 88 | yes | 30 |
| Anemia, Sickle Cell | HBB | yes | 1 | yes | 0 |
| Classical Phenylketonuria | PAH | yes | 1 | yes | 1 |
| Hemophilia A | F8 | yes | 3,381 | yes | 7 |
| Familial Retinoblastoma | RB1 | yes | 1 | yes | 4 |
| Hypercholesterolemia, Familial | LDLR | yes | 188 | yes | 35 |
| Tay-Sachs Disease | HEXA | yes | 290 | yes | 114 |

_Identical twins: other diseases with exactly the same gene set._

### Mean recall@50 of held-out disease genes, raw versus cleaned network

| Model | Raw: all | Raw: templated | Raw: not templated | Templates removed | Deduplicated |
|---|---|---|---|---|---|
| Gene popularity | 0.081 | 0.116 | 0.057 | 0.089 | 0.060 |
| Disease kNN (cosine) | 0.888 | 0.790 | 0.952 | 0.970 | 0.687 |
| Gene cosine | 0.606 | 0.670 | 0.563 | 0.695 | 0.442 |
| Resource allocation | 0.872 | 0.749 | 0.953 | 0.970 | 0.715 |
| Truncated SVD | 0.686 | 0.779 | 0.624 | 0.661 | 0.559 |

_Evaluated diseases: raw 5,929 (templated and other subsets shown separately); templates removed 3,564; deduplicated (one disease per identical gene set) 723. Bootstrap CIs over diseases in the text._

### Ranking metrics for held-out genes on the raw and deduplicated networks

| Model | AUC raw | AUC deduplicated | AP raw | AP deduplicated | MRR raw | MRR deduplicated |
|---|---|---|---|---|---|---|
| Gene popularity | 0.684 | 0.660 | 0.076 | 0.027 | 0.203 | 0.065 |
| Disease kNN (cosine) | 0.995 | 0.933 | 0.917 | 0.482 | 0.951 | 0.684 |
| Gene cosine | 0.937 | 0.843 | 0.572 | 0.279 | 0.778 | 0.458 |
| Resource allocation | 0.992 | 0.945 | 0.874 | 0.526 | 0.941 | 0.708 |
| Truncated SVD | 0.966 | 0.914 | 0.621 | 0.321 | 0.731 | 0.498 |

_AP: average precision; MRR: mean reciprocal rank of the first held-out gene._

### Recall@50 by number of known genes per disease (deduplicated network)

| Genes per disease | Diseases | Resource allocation | Gene popularity |
|---|---|---|---|
| 5-10 | 272 | 0.726 | 0.057 |
| 11-30 | 271 | 0.762 | 0.062 |
| 31-100 | 113 | 0.767 | 0.058 |
| 101-300 | 31 | 0.624 | 0.054 |
| >300 | 36 | 0.197 | 0.072 |

### Key quantities

| Quantity | Value |
|---|---|
| n_rows | 1,038,340 |
| n_edges | 1,018,047 |
| n_dup | 20,293 |
| n_genes | 3,659 |
| n_diseases | 8,250 |
| deg_median | 16 |
| n_dis_over_thousand | 113 |
| max_dis_degree | 3,470 |
| max_dis_name | Hemoglobin E Trait |
| pct_genes_max | 95 |
| n_templates | 69 |
| n_templated | 2,365 |
| pct_templated | 28.7 |
| pct_edges_templated | 86.3 |
| median_deg_templated | 249 |
| median_deg_other | 7 |
| top_template_word | OF |
| top_template_n | 476 |
| top_template_genes | 249 |
| syndrome_n | 499 |
| syndrome_genes | 801 |
| n_unique_sets | 1,516 |
| pct_in_dup | 93.4 |
| pct_elig_in_dup | 97.1 |
| n_elig | 5,929 |
| pct_twin_exact | 97.1 |
| pct_twin_08 | 97.7 |
| dedup_median_nn_jaccard | 0.44 |
| dedup_pct_nn_08 | 16.9 |
| canon_present | 10 |
| canon_total | 10 |
| canon_gene_linked | 10 |
| canon_median_genes | 138 |
| n_test_dd | 723 |
| n_diseases_dd | 1,516 |
| n_edges_dd | 70,482 |
| n_test_raw | 5,929 |
| n_test_clean | 3,564 |
| n_edges_clean | 139,465 |
| n_diseases_clean | 5,885 |
| rec_raw_pop | 0.081 |
| rec_raw_pop_ci | 0.081 (95% CI 0.077 to 0.085) |
| rec_rawt_pop | 0.116 |
| rec_rawt_pop_ci | 0.116 (95% CI 0.112 to 0.121) |
| rec_rawn_pop | 0.057 |
| rec_rawn_pop_ci | 0.057 (95% CI 0.052 to 0.063) |
| rec_clean_pop | 0.089 |
| rec_clean_pop_ci | 0.089 (95% CI 0.082 to 0.095) |
| rec_dd_pop | 0.060 |
| rec_dd_pop_ci | 0.060 (95% CI 0.049 to 0.072) |
| auc_dd_pop | 0.660 |
| ap_dd_pop | 0.027 |
| auc_raw_pop | 0.684 |
| auc_rawt_pop | 0.769 |
| auc_clean_pop | 0.764 |
| ap_clean_pop | 0.019 |
| mrr_clean_pop | 0.044 |
| rec_raw_knn | 0.888 |
| rec_raw_knn_ci | 0.888 (95% CI 0.881 to 0.894) |
| rec_rawt_knn | 0.790 |
| rec_rawt_knn_ci | 0.790 (95% CI 0.779 to 0.801) |
| rec_rawn_knn | 0.952 |
| rec_rawn_knn_ci | 0.952 (95% CI 0.946 to 0.958) |
| rec_clean_knn | 0.970 |
| rec_clean_knn_ci | 0.970 (95% CI 0.965 to 0.974) |
| rec_dd_knn | 0.687 |
| rec_dd_knn_ci | 0.687 (95% CI 0.660 to 0.712) |
| auc_dd_knn | 0.933 |
| ap_dd_knn | 0.482 |
| auc_raw_knn | 0.995 |
| auc_rawt_knn | 0.998 |
| auc_clean_knn | 0.993 |
| ap_clean_knn | 0.876 |
| mrr_clean_knn | 0.912 |
| rec_raw_genecos | 0.606 |
| rec_raw_genecos_ci | 0.606 (95% CI 0.597 to 0.614) |
| rec_rawt_genecos | 0.670 |
| rec_rawt_genecos_ci | 0.670 (95% CI 0.659 to 0.681) |
| rec_rawn_genecos | 0.563 |
| rec_rawn_genecos_ci | 0.563 (95% CI 0.551 to 0.575) |
| rec_clean_genecos | 0.695 |
| rec_clean_genecos_ci | 0.695 (95% CI 0.684 to 0.707) |
| rec_dd_genecos | 0.442 |
| rec_dd_genecos_ci | 0.442 (95% CI 0.414 to 0.472) |
| auc_dd_genecos | 0.843 |
| ap_dd_genecos | 0.279 |
| auc_raw_genecos | 0.937 |
| auc_rawt_genecos | 0.973 |
| auc_clean_genecos | 0.931 |
| ap_clean_genecos | 0.581 |
| mrr_clean_genecos | 0.770 |
| rec_raw_ra | 0.872 |
| rec_raw_ra_ci | 0.872 (95% CI 0.866 to 0.878) |
| rec_rawt_ra | 0.749 |
| rec_rawt_ra_ci | 0.749 (95% CI 0.737 to 0.761) |
| rec_rawn_ra | 0.953 |
| rec_rawn_ra_ci | 0.953 (95% CI 0.948 to 0.959) |
| rec_clean_ra | 0.970 |
| rec_clean_ra_ci | 0.970 (95% CI 0.965 to 0.974) |
| rec_dd_ra | 0.715 |
| rec_dd_ra_ci | 0.715 (95% CI 0.689 to 0.742) |
| auc_dd_ra | 0.945 |
| ap_dd_ra | 0.526 |
| auc_raw_ra | 0.992 |
| auc_rawt_ra | 0.990 |
| auc_clean_ra | 0.994 |
| ap_clean_ra | 0.904 |
| mrr_clean_ra | 0.943 |
| rec_raw_svd | 0.686 |
| rec_raw_svd_ci | 0.686 (95% CI 0.677 to 0.695) |
| rec_rawt_svd | 0.779 |
| rec_rawt_svd_ci | 0.779 (95% CI 0.767 to 0.790) |
| rec_rawn_svd | 0.624 |
| rec_rawn_svd_ci | 0.624 (95% CI 0.611 to 0.636) |
| rec_clean_svd | 0.661 |
| rec_clean_svd_ci | 0.661 (95% CI 0.647 to 0.673) |
| rec_dd_svd | 0.559 |
| rec_dd_svd_ci | 0.559 (95% CI 0.530 to 0.585) |
| auc_dd_svd | 0.914 |
| ap_dd_svd | 0.321 |
| auc_raw_svd | 0.966 |
| auc_rawt_svd | 0.998 |
| auc_clean_svd | 0.950 |
| ap_clean_svd | 0.411 |
| mrr_clean_svd | 0.513 |
| best_dd | Resource allocation |
| diff_best_pop_dd | +0.656 |
| diff_best_pop_dd_ci | +0.656 (95% CI +0.627 to +0.685) |
| best_clean | Disease kNN (cosine) |
| diff_best_pop_clean | +0.881 |
| diff_best_pop_clean_ci | +0.881 (95% CI +0.873 to +0.889) |
| best_raw | Disease kNN (cosine) |
| pct_test_templated | 40 |
| rec_small_best | 0.726 |
| rec_large_best | 0.197 |
| runtime_min | 0.9 |
