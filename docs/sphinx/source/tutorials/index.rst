Tutorials
=========

These tutorials introduce the fundamentals of ProteoPy and show how to use it
for common proteomics analysis workflows on published datasets.

**New to ProteoPy?** Start with :doc:`the proteodata format
<proteodata_basics>`, then follow the workflow that matches your data:
protein-level analysis or, for peptide-level data, proteoform inference.

ProteoPy fundamentals
---------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: The proteodata format
      :link: proteodata_basics
      :link-type: doc

      How ProteoPy stores protein- and peptide-level data in AnnData, how to
      build and validate your own object, and which pitfalls to avoid.

   .. grid-item-card:: Plotting in ProteoPy
      :link: plotting
      :link-type: doc

      Shared plotting concepts, such as ordering, colors and saving, and a
      tour of the essential plots along a typical analysis.

.. toctree::
   :hidden:
   :maxdepth: 1

   The proteodata format <proteodata_basics>
   Plotting in ProteoPy <plotting>

Protein-level analysis
----------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Proteome remodeling during human erythropoiesis
      :link: karayel-2020_proteome-remodeling-during-human-erythropoiesis
      :link-type: doc

      A complete workflow: quality control, normalization, imputation,
      exploratory analysis and differential abundance across five
      differentiation stages.

      +++
      Karayel et al., 2020

.. toctree::
   :hidden:
   :maxdepth: 1

   karayel-2020_proteome-remodeling-during-human-erythropoiesis

Proteoform inference
--------------------

These workflows use the COPF algorithm to find groups of peptides from the
same protein that behave differently across samples.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Tissue-specific proteoforms across five mouse organs
      :link: bludau-2021_tissue-specific-proteoform-inference-across-five-mouse-organs
      :link-type: doc

      The core COPF workflow, reproducing the proteoform groups reported in
      the original publication. Start here if you are new to COPF.

      +++
      Bludau et al., 2021

   .. grid-item-card:: Proteoforms across subcellular fractions of HeLa cells
      :link: schessner-2023_proteoform-inference_cellular-fractions
      :link-type: doc

      Batch-aware COPF on replicated DIA-NN data, from the search engine
      report to the interpretation of individual hits.

      +++
      Schessner et al., 2023

.. toctree::
   :hidden:
   :maxdepth: 1

   bludau-2021_tissue-specific-proteoform-inference-across-five-mouse-organs
   schessner-2023_proteoform-inference_cellular-fractions
