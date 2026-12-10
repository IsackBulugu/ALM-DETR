import numpy as np
from evaluation.metrics import iou_matrix,summarize,size_mask
from statistical_analysis.analyze import holm_adjust
from robustness.perturbations import perturb

def test_iou_identical():
    boxes=[[.5,.5,.2,.2]]
    assert np.isclose(iou_matrix(boxes,boxes)[0,0],1)

def test_perfect_detection():
    p=[{'boxes':[[.5,.5,.2,.2]],'scores':[.95]}]
    m=summarize(p,[[[.5,.5,.2,.2]]])
    assert m['TP']==1 and m['FP']==0 and m['FN']==0
    assert np.isclose(m['AP50_95'],1)

def test_empty_image_false_positive():
    p=[{'boxes':[[.5,.5,.2,.2]],'scores':[.9]},{'boxes':[[.5,.5,.2,.2]],'scores':[.8]}]
    m=summarize(p,[[[.5,.5,.2,.2]],[]])
    assert (m['TP'],m['FP'],m['FN'])==(1,1,0)

def test_small_medium_large():
    g=[[.5,.5,.01,.01],[.5,.5,.1,.1],[.5,.5,.3,.3]]
    assert [int(size_mask(g,c).sum()) for c in ('small','medium','large')]==[1,1,1]

def test_holm_monotonic():
    assert holm_adjust([.01,.03,.04])==[.03,.06,.06]

def test_perturbations():
    im=np.full((24,32,3),128,np.uint8)
    assert perturb(im,'low_brightness',2).mean()<im.mean()
    assert np.array_equal(perturb(im,'gaussian_noise',1,12),perturb(im,'gaussian_noise',1,12))

def test_audit_small_dataset(tmp_path):
    from PIL import Image
    from datasets.audit import audit
    for split in ('train','val','test'):
        image_dir=tmp_path/'images'/split; label_dir=tmp_path/'labels'/split
        image_dir.mkdir(parents=True);label_dir.mkdir(parents=True)
        # Unique pixel content in every split.
        color={'train':40,'val':90,'test':150}[split]
        Image.new('RGB',(16,16),(color,color,color)).save(image_dir/'leaf.png')
        (label_dir/'leaf.txt').write_text('0 0.5 0.5 0.2 0.2\n')
    r=audit(tmp_path)
    assert r['valid'] and r['splits']['test']['boxes']==1

def test_audit_detects_hash_leakage(tmp_path):
    from PIL import Image
    from datasets.audit import audit
    for split in ('train','val','test'):
        image_dir=tmp_path/'images'/split;label_dir=tmp_path/'labels'/split
        image_dir.mkdir(parents=True);label_dir.mkdir(parents=True)
        Image.new('RGB',(16,16),(40,40,40)).save(image_dir/'leaf.png')
        (label_dir/'leaf.txt').write_text('')
    r=audit(tmp_path)
    assert not r['valid'] and r['duplicate_hash_count']>=1
