# Dataset

Download `pavia-u.mat` from the IEEE GRSS Hyperspectral Remote Sensing Scenes page:

**URL:** https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes

Look for **Pavia University** and download the `.mat` file.  
Place it at `data/pavia-u.mat` (this directory).

The file is ~60 MB and contains:
- `data`: 610×340×103 array (ROSIS sensor, 103 spectral bands)
- `map`: 610×340 ground-truth labels (9 land-cover classes, 0 = unlabeled)
