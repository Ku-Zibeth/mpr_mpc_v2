from types import SimpleNamespace
from PIL import Image
import numpy as np
from Visualization.rendering import StreamingGIF,DualView


def test_streaming_gif_frame_colors_durations_and_dimensions(tmp_path):
    path=tmp_path/'dual.gif';writer=StreamingGIF(path)
    writer.append(Image.new('RGB',(1280,704),(10,100,200)),0.)
    writer.append(Image.new('RGB',(1280,704),(180,40,20)),.2)
    writer.close()
    with Image.open(path) as im:
        assert im.size==(1280,704) and im.n_frames==2
        assert im.convert('RGB').getpixel((0,0))==(10,100,200)
        assert im.info['duration']==200
        im.seek(1)
        assert im.convert('RGB').getpixel((0,0))==(180,40,20)
        assert im.info['duration']==1500


def test_path_legends_do_not_show_disabled_sac_or_mppi():
    view=DualView('test')
    for sac,mppi,count in [(False,False,1),(True,False,2),(False,True,2),(True,True,3)]:
        path=SimpleNamespace(xy=np.zeros((2,2)))
        result=SimpleNamespace(stage=SimpleNamespace(use_residual=sac,use_mppi=mppi),
            coarse_path=path,refined_path=path,debug={'final_mppi_xy':path.xy})
        paths=view.paths(result)
        assert len(paths)==count
        colors=[p[1] for p in paths]
        assert ((30,210,235) in colors)==mppi
        assert ((230,45,35) in colors)==sac
    assert view.paths(None)==[]
