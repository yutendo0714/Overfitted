from overfitted.paths import workdir_meta


def test_workdir_meta_plain(tmp_path):
    wd = tmp_path / "E0001" / "kodak" / "kodim01" / "lmbda-0.001"
    wd.mkdir(parents=True)
    (wd / "0000-decoded-kodim01.png").touch()
    m = workdir_meta(wd)
    assert (m["set"], m["stem"], m["tag"], m["lmbda"]) == ("kodak", "kodim01", "lmbda-0.001", 1e-3)


def test_workdir_meta_variants(tmp_path):
    wd = tmp_path / "E0040" / "kodak" / "kodim08" / "hop" / "rep0" / "lmbda-0.001"
    wd.mkdir(parents=True)
    (wd / "0000-decoded-kodim08.png").touch()
    m = workdir_meta(wd)
    assert (m["set"], m["stem"], m["tag"]) == ("kodak", "kodim08", "hop/rep0/lmbda-0.001")


def test_workdir_meta_no_png_falls_back(tmp_path):
    wd = tmp_path / "E0013" / "div2k-valid" / "0828" / "lmbda-0.02"
    wd.mkdir(parents=True)
    m = workdir_meta(wd)
    assert (m["set"], m["stem"], m["lmbda"]) == ("div2k-valid", "0828", 0.02)
