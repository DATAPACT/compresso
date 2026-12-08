## Train on less data, keep what matters: Compresso 0.2.0

**Compresso 0.2.0** is now available. It helps teams that train or fine-tune AI models on limited computing resources to cut a large training dataset down to a smaller set that still represents all of it.

Compresso does not pick examples at random. It keeps a set of examples such that every example in the original data has a close match in the kept set, with a guaranteed maximum distance. Near-duplicates are dropped, and rare but important cases are kept. In this release, users can prune text and conversation datasets with millions of examples, and they can state their compute budget directly ("two days on four GPUs"). Compresso then works out how much data fits in that budget. The update also makes Compresso an installable Python library, with a ready-made recipe for SPEFTR, the DataPACT fine-tuning toolkit developed at JSI, so pruning can be added to an existing training pipeline in one step.

“Many teams cannot afford to train on all the data they have. Compresso lets them choose a smaller dataset that still covers the full one, so the compute budget goes to examples that add something new.” — Tong Chen, Postdoc, University of Copenhagen

The tool is available to deploy as open source (MIT licence) at https://github.com/DATAPACT/compresso. To get started, follow the installation steps in the documentation, or contact [Tong Chen](mailto:toch@di.ku.dk) at the University of Copenhagen.

More information: https://github.com/DATAPACT/compresso/blob/main/docs/README.md

**Acknowledgement:** The development and integration of this tool was funded by the DataPACT project, EC Horizon Europe Grant Agreement No. 101189771 (https://cordis.europa.eu/project/id/101189771)
