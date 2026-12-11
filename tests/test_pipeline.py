import json

from artnet.evaluate import evaluate
from artnet.train import TrainConfig, train
from artnet.visualize import visualize


def test_train_evaluate_visualize_end_to_end(raw_dataset, tmp_path):
    cfg = TrainConfig(
        data_dir=str(raw_dataset), cache_dir=str(tmp_path / "cache"), out_dir=str(tmp_path / "run"),
        cache_short_side=80, crop_size=64, eval_resize=72, epochs=2, batch_size=8,
        num_workers=0, val_frac=0.25, test_frac=0.25,
    )
    run = train(cfg)
    assert (run / "best.pt").exists()
    assert len(json.loads((run / "classes.json").read_text())) == 4

    metrics = evaluate(run, tta=True, batch_size=4, num_workers=0)
    assert 0 <= metrics["top1"] <= 1

    out = visualize(run, steps=2, artists=["Claude_Monet"], num_workers=0, batch_size=4)
    assert (out / "cards" / "01_Claude_Monet.png").exists()
    assert (out / "latent_tsne.png").exists()
    assert (out / "class_atlas.png").exists()
