import statistics
import time

import cv2
import torch
from detectron2.data import MetadataCatalog
from detectron2.engine.defaults import DefaultPredictor
from detectron2.utils.video_visualizer import VideoVisualizer
from detectron2.utils.visualizer import ColorMode, Visualizer


class PredictionRuntime:
    def __init__(self, cfg):
        self.metadata = MetadataCatalog.get(cfg.DATASETS.TEST[0])
        self.instance_mode = ColorMode.IMAGE
        self.predictor = DefaultPredictor(cfg)

    def run_on_image(self, image):
        vis_output = None
        predictions = self.predictor(image)
        image = image[:, :, ::-1]
        visualizer = Visualizer(image, self.metadata, instance_mode=self.instance_mode)
        instances = predictions["instances"].to(torch.device("cpu"))
        vis_output = visualizer.draw_instance_predictions(predictions=instances)

        return predictions, vis_output

    def _frame_from_video(self, video):
        while video.isOpened():
            success, frame = video.read()
            if success:
                yield frame
            else:
                break

    def run_on_video(self, video):
        v = VideoVisualizer(self.metadata, self.instance_mode)

        def process_predictions(frame, predictions, fpss):
            start_time = time.time()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            predictions = predictions["instances"].to(torch.device("cpu"))
            vis_frame = v.draw_instance_predictions(frame, predictions)
            vis_frame = cv2.cvtColor(vis_frame.get_image(), cv2.COLOR_RGB2BGR)
            elapsed = time.time() - start_time
            fps = 1.0 / elapsed
            print(fps)
            fpss.append(fps)
            return vis_frame

        frame_gen = self._frame_from_video(video)
        fpss = []
        for frame in frame_gen:
            yield process_predictions(frame, self.predictor(frame), fpss)

        print(statistics.fmean(fpss))

