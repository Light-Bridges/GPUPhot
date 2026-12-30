Citing GPUPhot
==============

If you use **GPUPhot** in academic research, observations, or scientific publications, please cite the framework paper and reference the Astrophysics Source Code Library (ASCL) record.

Companion Manuscripts
---------------------

1. **Framework & Distributed Architecture (Paper):**
   Lemes-Perera, S., Alarcon, M. R., Serra-Ricart, M., & Caballero-Gil, P.
   *"GPUPhot: A Python Framework for High-Performance GPU-Accelerated Photometry and Distributed Astronomical Data Reduction"*,
   *Astronomy and Computing*, 59, 101238 (2027). `doi:10.1016/j.ascom.2026.101238 <https://doi.org/10.1016/j.ascom.2026.101238>`_, `arXiv:2609.32375 <https://arxiv.org/abs/2609.32375>`_ [astro-ph.IM].

2. **Kernel-Based Photometric Algorithms (Companion Paper):**
   Alarcon, M. R., Lemes-Perera, S., Serra-Ricart, M., & Licandro, J.
   *"GPUPhot: Kernel-based Algorithms for Point-source Detection and Photometry with a Spatially Variable Point-spread Function"*,
   *The Astrophysical Journal Supplement Series*, 287(2), 69 (2026). `doi:10.3847/1538-4365/aeb2f8 <https://doi.org/10.3847/1538-4365/aeb2f8>`_, `arXiv:2611.03753 <https://arxiv.org/abs/2611.03753>`_ [astro-ph.IM].

Persistent Software Archive (Zenodo)
------------------------------------

GPUPhot is archived in Zenodo with a permanent Digital Object Identifier:

* **DOI:** `10.5281/zenodo.23098402 <https://doi.org/10.5281/zenodo.23098402>`_
* **Release:** v1.0.1

Astrophysics Source Code Library (ASCL)
---------------------------------------

GPUPhot is registered in the `Astrophysics Source Code Library <https://ascl.net/2610.005>`_:

* **ASCL Record:** `ascl:2610.005 <https://ascl.net/2610.005>`_
* **NASA ADS Bibcode:** `2026ascl.soft10005L <https://ui.adsabs.harvard.edu/abs/2026ascl.soft10005L/abstract>`_

When citing the code package directly in papers using the standard AASTeX/ASCL convention:

.. code-block:: latex

   \software{GPUPhot \citep{gpuphot_ascl}}

BibTeX Entries
--------------

.. code-block:: bibtex

   @article{gpuphot2027,
     author        = {Lemes-Perera, Samuel and Alarcon, Miguel R. and Serra-Ricart, Miquel and Caballero-Gil, Pino},
     title         = {{GPUPhot: A Python Framework for High-Performance GPU-Accelerated Photometry and Distributed Astronomical Data Reduction}},
     journal       = {Astronomy and Computing},
     volume        = {59},
     pages         = {101238},
     month         = apr,
     year          = {2027},
     issn          = {2213-1337},
     doi           = {10.1016/j.ascom.2026.101238},
     url           = {https://doi.org/10.1016/j.ascom.2026.101238},
     eprint        = {2609.32375},
     archivePrefix = {arXiv},
     primaryClass  = {astro-ph.IM}
   }

   @article{gpuphot_algorithms2026,
     author        = {Alarcon, Miguel R. and Lemes-Perera, Samuel and Serra-Ricart, Miquel and Licandro, Javier},
     title         = {{GPUPhot: Kernel-based Algorithms for Point-source Detection and Photometry with a Spatially Variable Point-spread Function}},
     journal       = {The Astrophysical Journal Supplement Series},
     volume        = {287},
     number        = {2},
     pages         = {69},
     month         = dec,
     year          = {2026},
     doi           = {10.3847/1538-4365/aeb2f8},
     url           = {https://doi.org/10.3847/1538-4365/aeb2f8},
     eprint        = {2611.03753},
     archivePrefix = {arXiv},
     primaryClass  = {astro-ph.IM}
   }

   @software{gpuphot_zenodo,
     author        = {Lemes-Perera, Samuel and Alarcon, Miguel R.},
     title         = {{Light-Bridges/GPUPhot: GPUPhot v1.0.1}},
     month         = oct,
     year          = {2026},
     publisher     = {Zenodo},
     version       = {v1.0.1},
     doi           = {10.5281/zenodo.23098402},
     url           = {https://doi.org/10.5281/zenodo.23098402}
   }

   @software{gpuphot_ascl,
     author        = {Lemes-Perera, Samuel and Alarcon, Miguel R. and Serra-Ricart, Miquel and Caballero-Gil, Pino},
     title         = {{GPUPhot: GPU-accelerated photometry and astrometry of astronomical images}},
     howpublished  = {Astrophysics Source Code Library, record ascl:2610.005},
     month         = oct,
     year          = {2026},
     eid           = {ascl:2610.005},
     archivePrefix = {ascl},
     eprint        = {2610.005},
     adsurl        = {https://ui.adsabs.harvard.edu/abs/2026ascl.soft10005L},
     url           = {https://ascl.net/2610.005}
   }

Acknowledgements
----------------

When acknowledging GPUPhot in observational papers, please consider the following text:

.. note::

   *"This work made use of GPUPhot, a GPU-accelerated astronomical photometry and astrometry pipeline developed by Light Bridges S.L. and Universidad de La Laguna."*
