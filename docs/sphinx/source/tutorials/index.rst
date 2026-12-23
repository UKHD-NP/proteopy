Tutorials
=========

See what ProteoPy can do in the workflows below, each a complete analysis of a
published dataset. If you like what you see, continue with the :ref:`basics
<tutorials-basics>` for general usage tutorials.

Workflows
---------

Pick the workflow closest to your own data.

.. list-table::
   :header-rows: 1
   :widths: 25 31 14 13 17
   :class: wrap-table

   * - Workflow
     - Description
     - Level of analysis
     - Acquisition
     - Modality
   * - :doc:`Proteome remodeling during human erythropoiesis
       <karayel-2020_proteome-remodeling-during-human-erythropoiesis>`
     - Quality control, preprocessing and differential abundance across five
       differentiation stages (Karayel et al., 2020).
     - Protein
     - DIA
     - Whole proteome
   * - :doc:`Tissue-specific proteoforms across five mouse organs
       <bludau-2021_tissue-specific-proteoform-inference-across-five-mouse-organs>`
     - Proteoform group inference with COPF, reproducing the published
       results (Bludau et al., 2021).
     - Peptide / proteoform
     - DIA (SWATH-MS)
     - Whole proteome
   * - :doc:`Proteoforms across subcellular fractions of HeLa cells
       <schessner-2023_proteoform-inference_cellular-fractions>`
     - Batch-aware COPF across replicates, from the DIA-NN report to
       individual hits (Schessner et al., 2023).
     - Peptide / proteoform
     - DIA
     - Subcellular fractionation
   * - :doc:`Proteoform inference on a negative control dataset
       <collins-2017_batch-aware-copf-validation_multilab-ctrl>`
     - Original and batch-aware COPF compared on one cell lysate measured in
       eleven laboratories, where no proteoform groups are expected (Collins
       et al., 2017).
     - Peptide / proteoform
     - DIA (SWATH-MS)
     - Whole proteome

.. toctree::
   :hidden:
   :maxdepth: 1

   karayel-2020_proteome-remodeling-during-human-erythropoiesis
   bludau-2021_tissue-specific-proteoform-inference-across-five-mouse-organs
   schessner-2023_proteoform-inference_cellular-fractions
   collins-2017_batch-aware-copf-validation_multilab-ctrl

.. _tutorials-basics:

ProteoPy basics
---------------

.. toctree::
   :maxdepth: 1

   Plotting in ProteoPy <plotting>
   The proteodata format <proteodata_basics>
