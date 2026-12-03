# COLMAP SfM and MVS workflow: feature extraction, matching, sparse, dense and mesh.
# Run this file independently; modify parameters in the main block.

import subprocess
from pathlib import Path

# Install COLMAP separately and add executable to PATH. Dense PatchMatch needs compatible GPU build.
COLMAP='colmap'
IMAGES=Path('images').resolve()
WORK=Path('reconstruction').resolve()
DENSE=False # set True after sparse reconstruction; requires supported GPU for PatchMatch

def run(*args):
    print('Running:',*args); subprocess.run([COLMAP,*map(str,args)],check=True)

if __name__=='__main__':
    if not IMAGES.is_dir(): raise FileNotFoundError(IMAGES)
    WORK.mkdir(exist_ok=True); sparse=WORK/'sparse'; sparse.mkdir(exist_ok=True); db=WORK/'database.db'
    run('feature_extractor','--database_path',db,'--image_path',IMAGES)
    run('exhaustive_matcher','--database_path',db)
    run('mapper','--database_path',db,'--image_path',IMAGES,'--output_path',sparse)
    models=[p for p in sparse.iterdir() if p.is_dir() and (p/'points3D.bin').exists()]
    if not models: raise RuntimeError('No sparse model; increase overlap/texture')
    model=max(models,key=lambda p:(p/'points3D.bin').stat().st_size)
    run('model_converter','--input_path',model,'--output_path',WORK/'sparse.ply','--output_type','PLY')
    if DENSE:
        dense=WORK/'dense'; dense.mkdir(exist_ok=True)
        run('image_undistorter','--image_path',IMAGES,'--input_path',model,'--output_path',dense,'--output_type','COLMAP')
        run('patch_match_stereo','--workspace_path',dense,'--workspace_format','COLMAP','--PatchMatchStereo.geom_consistency','true')
        run('stereo_fusion','--workspace_path',dense,'--workspace_format','COLMAP','--input_type','geometric','--output_path',dense/'fused.ply')
        run('poisson_mesher','--input_path',dense/'fused.ply','--output_path',dense/'mesh.ply')
    # If CPU-only, use COLMAP GUI feature/matching CPU settings (flag names vary by version).
    # Capture many overlapping views with parallax; avoid moving subjects and reflective surfaces.
