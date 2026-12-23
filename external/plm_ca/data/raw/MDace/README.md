This data was originally copied from the MDACE authors' repository, `3mcloud/MDACE`, which is no longer available at its original address.

The annotation tree under this directory was inherited from the upstream PLM-CA repository at the commit linked in the top-level `README.md`; this project does not modify it. MDACE was released under the MIT License, as stated in the [paper](https://aclanthology.org/2023.acl-long.416).

If this tree needs to be restored, copy it from the
[upstream PLM-CA repository](https://github.com/JoakimEdin/explainable-medical-coding/tree/8269cc7246b88fa5dd299191713ed7475b908537/data/raw/MDace):

- `data/raw/MDace/Inpatient` -> `external/plm_ca/data/raw/MDace/Inpatient`
- `data/raw/MDace/Profee` -> `external/plm_ca/data/raw/MDace/Profee`

The PLM-CA preparation script reads these exact local paths.

Please cite their work if you use this data.

Citation:
```
@inproceedings{cheng-etal-2023-mdace,
    title = "{MDACE}: {MIMIC} Documents Annotated with Code Evidence",
    author = "Cheng, Hua  and
      Jafari, Rana  and
      Russell, April  and
      Klopfer, Russell  and
      Lu, Edmond  and
      Striner, Benjamin  and
      Gormley, Matthew",
    booktitle = "Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2023",
    address = "Toronto, Canada",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.acl-long.416",
    pages = "7534--7550",
    abstract = "We introduce a dataset for evidence/rationale extraction on an extreme multi-label classification task over long medical documents. One such task is Computer-Assisted Coding (CAC) which has improved significantly in recent years, thanks to advances in machine learning technologies. Yet simply predicting a set of final codes for a patient encounter is insufficient as CAC systems are required to provide supporting textual evidence to justify the billing codes. A model able to produce accurate and reliable supporting evidence for each code would be a tremendous benefit. However, a human annotated code evidence corpus is extremely difficult to create because it requires specialized knowledge. In this paper, we introduce MDACE, the first publicly available code evidence dataset, which is built on a subset of the MIMIC-III clinical records. The dataset {--} annotated by professional medical coders {--} consists of 302 Inpatient charts with 3,934 evidence spans and 52 Profee charts with 5,563 evidence spans. We implemented several evidence extraction methods based on the EffectiveCAN model (Liu et al., 2021) to establish baseline performance on this dataset. MDACE can be used to evaluate code evidence extraction methods for CAC systems, as well as the accuracy and interpretability of deep learning models for multi-label classification. We believe that the release of MDACE will greatly improve the understanding and application of deep learning technologies for medical coding and document classification.",
}
```
