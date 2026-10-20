from __future__ import annotations
from comfy_api.latest import io
from . import families


class NKDQwenReferenceControl(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="NKDQwenReferenceControl",
            display_name="😺NKD Qwen Reference Control",
            category="😺NKD Nodes/Qwen",
            description=(
                "Full control of ONE reference image. Sets how STRONG it is (with an "
                "optional per-step curve) and, if you connect a mask, confines WHERE it "
                "applies on the canvas. Leave the mask unconnected to use it purely as a "
                "strength control. Chain one per reference; put it on the model line "
                "between Presampling and your sampler."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Int.Input("reference_index", default=1, min=0, max=15,
                    tooltip="Which reference this node controls. 0 = the main reference (ref_0), 1 = ref_1, … in the order connected."),
                io.Float.Input("schedule", force_input=True, optional=True,
                    tooltip=(
                        "Optional per-step curve in [0,1] (e.g. the FLOAT output of NKD "
                        "Sigmas Curve) that MULTIPLIES the strength across denoise steps. "
                        "Leave unconnected for a flat strength."
                    )),
                io.Float.Input("weight", default=1.0, min=0.0, max=4.0, step=0.05, display_name="Strength",
                    tooltip=(
                        "How much the model listens to this reference. 1.0 = no change, "
                        "below 1 dilutes it (0 = its pixels are ignored), above 1 makes it "
                        "dominate. A connected curve multiplies this per step."
                    )),
                io.Mask.Input("mask", optional=True,
                    tooltip=(
                        "Optional zone (in canvas coordinates) to confine the reference to. "
                        "Connect it to turn on regional control; leave it unconnected for a "
                        "pure strength node."
                    )),
                io.Float.Input("region_weight", default=1.0, min=0.0, max=4.0, step=0.05,
                    tooltip="(Regional) how strongly the reference shows up INSIDE the zone. 1.0 = normal, up to 4 reinforces."),
                io.Float.Input("outside_suppression", default=1.0, min=0.0, max=1.0, step=0.05,
                    tooltip="(Regional) how much the reference is held back OUTSIDE the zone. 1.0 = only inside the zone; 0.0 = no restriction."),
                io.Float.Input("region_hardness", default=0.0, min=0.0, max=1.0, step=0.05,
                    tooltip="(Regional) crispness of the zone edge. 0.0 = soft falloff; 1.0 = hard edge. Raise it if the reference bleeds outside the mask."),
            ],
            outputs=[io.Model.Output("model")],
        )

    @classmethod
    def execute(cls, model, reference_index: int = 1, schedule=None, weight: float = 1.0, mask=None,
                region_weight: float = 1.0, outside_suppression: float = 1.0,
                region_hardness: float = 0.0) -> io.NodeOutput:
        family = families.detect(model)
        if mask is not None and mask.max().item() <= 0.0:
            mask = None
        control = family.RefControl(
            index=reference_index, weight=weight, schedule=schedule, mask=mask,
            region_weight=region_weight, outside_suppression=outside_suppression,
            region_hardness=region_hardness)
        return io.NodeOutput(family.add_ref_control(model, control))
