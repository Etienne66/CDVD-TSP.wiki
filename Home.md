# Welcome to the CDVD-TSP wiki!

## Notes
* Original code used a patch size of 256 pixels
* All train/ground truth data is 1280w x 720h pixels
* Model takes in 3 frames to reconstruct 1 center frame
* Original implementation takes 5 frames reduces to 3 frames and then to 1 frame
* Original Loss Function was based on the 3 frames from Stage 1 and 1 frame from Stage 2
  * This weighted the training to favor gains in Stage 1
  * Tested with only 1 frame from Stage 2 for the loss calculation but it was obvious that the model improved faster with a frame from Stage 1 & 2
  * If original Stage 3 training was done in a similar fashion then the loss was calculated by 5 frames from Stage 1, 3 frames from Stage 2, and 1 from Stage 1.
    * To me this would bias the training towards getting good results from Stage 1 and Stage 2 and mostly ignoring Stage 3.
    * I believe this is the reason they did not see much gain from training for Stage 3.
  * Changed to only have one frame from stage 1 and stage 2. The same frame.
    * This worked but was still unstable and gains (PSNR & SSIM) would drop suddenly and not recover very quickly as the epochs continued
  * Found further research in forums indicating that multiple losses should have their backward loss propagation calculated separately with `retain_graph = True` for all but the last.<br/>
    i.e.:
    ```python
    loss[Stage1].backward(retain_graph = True)
    loss[Stage2].backward(retain_graph = True)
    loss[Stage3].backward()
    ```
    * For a 2 Stage model, this results in 3 frames being used for Stage 1 calculations and 1 frame for Stage 2 per iteration
    * For a 3 Stage model, this results in 5 frames for Stage 1, 3 frames for Stage 2, and 1 frame from Stage 3 per iteration
    * Early test results on a 2 Stage model shows that the training is much more stable and similar to training for a Stage 1 model
    * Using separate backward for each stage uses more GPU memory and reduces the patch size that can be used
* On an Nvidia RTX 2060 Super GPU with 8gb
  * Testing for DVD
    * 5 frames takes about 0:51:00 per epoch
      * reduced time to 0:41:00 per epoch by setting `torch.backends.cudnn.benchmark = True`
    * 3 frames takes about 0:16:00 per epoch
      * reduced time to 0:11:00 per epoch by setting `torch.backends.cudnn.benchmark = True`
  * Patch size 256 & 5 frames: maximum batch size is 3 (original settings)
    * Training for DVD takes about 1:10:00 per epoch
    * Because of the reduced patch size of 256 the author used it leads to a large chance that a frame may not have any significant blur
    * Tends to be large drops in PSNR & SSIM and large raises in loss even after several epochs
      * At Epoch 49 during a `OneCycleLR` experiment the PSNR dropped lower than it was during Epoch 1
    * `OneCycleLR` not possible due to these large fluctuations in PSNR, SSIM and the Loss functions.
    * Need to retest with loss from Stage 1 and Stage 2. This was with only loss from Stage 2.
  * Patch size 448 & 5 frames: maximum batch size is 1
    * Training for DVD takes about 3:10:00 per epoch
    * Training for DVD takes about 5:00:00 per epoch with separated Stage 1 & 2 backward loss propagation 
    * The larger patch size of 448 does improve faster than the patch size of 256
    * Testing eventually had a large drop in gain and a large increase in losses. `OneCyclLR` does not appear to be a good fit for this model at less than a patch size of 720
  * Patch size 720 & 3 frames: maximum batch size is 1
    * This appears to be what the paper describes as training without cascading 
    * Training for DVD takes about 1:50:00 per epoch
    * Results after 100 epochs has AVG-PSNR=31.143, AVG-SSIM=0.9119
    * Training to 150 epochs should get it closer or better than original paper
    * Testing model at 5 frames(Stage 2) shows that results are not scalable... AVG-PSNR=28.035, AVG-SSIM=0.8757
  * Patch size 256 & 7 frames, batch size is 1, Stage 3 model
    * With pre-trained model `CDVD_TSP_DVD_Convergent.pt`
    * Separate backwards for each stage
    * Training with DVD/REDS/GOPRO datasets combined
    * Duration of 1 epoch is 30 hours
    * Gain increasing slowly but steady.
    * Graphs of total losses per stage during training indicates the model is very unstable
  * Checkpointing allows for larger patch size with limited GPU memory
    * Large patch sizes are more stable during training but GPU memory limits the patch size
    * Separate backwards for each stage
    * * **Currently testing a patch size of 512 on a Stage 3 model**
      * Waiting on first epoch to complete to see how stable the model is with the increased patch size but appears to be more stable so far.
      * With pre-trained model `CDVD_TSP_DVD_Convergent.pt`
      * Training with DVD/REDS/GOPRO datasets combined
      * Duration of 1 epoch is 100 hours
        * This is about 3.5 times as long as training with the same dataset with a 256 patch size which took about 30 hours with no checkpointing for the same combined datasets.
        * But the amount of data being processed is 4 times as much so overall it is faster with checkpointing.
* Testing of CDVD_TSP_DVD_Convergent.pt model provided by author
  * Authors test at 5 frames(Stage 2)... AVG-PSNR=32.295, AVG-SSIM=0.929
  * Testing at 7 frames(Stage 3) shows... AVG-PSNR=31.426, AVG-SSIM=0.9219
    * Paper shows model trained at Stage 3 with a AVG-PSNR=32.20, AVG-SSIM=0.9272
  * Testing at 3 frames(Stage 1) shows... AVG-PSNR=31.513, AVG-SSIM=0.916
    * Paper shows model trained at Stage 1 with a AVG-PSNR=31.59, AVG-SSIM=0.9161
    * This appears to be how the author obtained his Stage 1 results but with the CDVD_TSP_DVD_Paper.pt model
  * It appears that a model trained at Stage 2 can replicate the results for Stage 1 but the converse is not true.
* Most researchers seem to have either Dual GPUs or a single GPU with a large amount of memory
* Training takes a lot more GPU memory than Testing due to [Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html)
* Testing is using a batch size of 1 and uses the full image size
  * Increasing batch size increases the amount of Shared GPU Memory used but does not seem to increase performance.
* Loss function is `1*L1+2*HEM`
  * `HEM = L1(HEM_MASK)`
* Both models are trained simultaneously
  * flow_net
    * a derivative of the pytorch-pwc
    * Starts with the pretrained model `network-default.pytorch`
  * recons_net
    * takes 2 flows and 2 warped frames from flow_net to reconstruct the center frame
* Model does not change size when the number of trained frames is changed nor when the number of stages is changed
  * I still have a lot to learn about neural networks.
## More details about research
* Changed loss function to `0.84*MSL + 0.16*L1 + 2*HML`
  * `MSL = (1 - MS-SSIM)` Needed so that it acts like a loss function
  * `HML = 0.84*MSL(HEM_MASK) + 0.16*L1(HEM_MASK)`
    * Created separate High Example Mining derivative function to be consistent with the new loss function
    * I was doing most of my tests without HML and found that it greatly stabilizes the learning curve
    * Not every frame has a significant blur. This is exacerbated by the fact that the patch size is only a small portion of the frame.
    * Hard Example Mining is used to focus the training on the areas of interest in a frame by comparing the Ground Truth to the deblurred frame
    * If the model has already done very well with the existing blur then the Hard Example Mining will focus on other areas
  * The research for "Loss Functions For Image Restoration With Neural Networks" indicates that this loss function gives results that are more visually appealing.
  * [Research Paper](https://arxiv.org/pdf/1511.08861.pdf)
  * [Source Code](https://github.com/NVlabs/PL4NN)
  * [Supplementary Material](http://research.nvidia.com/publication/loss-functions-image-restoration-neural-networks)
  * Used MM-SSIM function from [Fast and differentiable MS-SSIM and SSIM for pytorch. ](https://github.com/VainF/pytorch-msssim)
* Changed scheduler from `StepLR` to `OneCycleLR` and changed optimizer from `Adam` to `AdamW` to implement [Super-Convergence](https://towardsdatascience.com/super-convergence-with-just-pytorch-c223c0fc1e51)
  * A better explanation of [The 1cycle policy](https://sgugger.github.io/the-1cycle-policy.html)
  * Implemented [PyTorch learning rate finder](https://github.com/davidtvs/pytorch-lr-finder)
    * For loss function `0.84*MSL+0.16*L1` the ranges is `min_lr = 6e-6` to `max_lr = 2.5e-5`
      * This is with 5 frames, batch size of 3, and patch size of 256
    * For original loss function `1*L1+2*HEM` the ranges is `min_lr = 3e-6` to `max_lr = 8e-6`
      * Original starting `lr = 1e-4` which is far above the range that is stable
  * Tried multiple times but inevitably there would be a large drop in gains and a sharp rise in losses at some point during the training. This seems directly attributable to using such a small patch size that a lot of time is wasted testing frames that don't have any blur. Only when using a patch size of 720 did this issue seem to disappear.
* Changed patch size to 720 pixels with a batch size of 1.
  * This maxes out a Nvidia RTX 2060 Super GPU with 8gb
  * I felt the patch size was so small that it could miss a lot of motion in frames because the location of the patch window is random.
* Checkpointing to reduce the amount of GPU Memory used at the cost of taking longer
  * [PyTorch Memory optimizations via gradient checkpointing](https://github.com/prigoyal/pytorch_memonger)
  * `torch.utils.checkpoint` is used to not save gradients during a forward pass but instead to recalculate during the backward pass
  * Due to the fact that the inputs for the model do not require gradients a dummy gradient is provided.
    * "NOTE: In case of checkpointing, if all the inputs don't require grad but the outputs do, then if the inputs are passed as is, the output of Checkpoint will be variable which don't require grad and autograd tape will break there. To get around, you can pass a dummy input which requires grad but isn't necessarily used in computation."


## To Do
* If results are still insufficient will change the flow model. Looking at the following code
  * [RAFT: Recurrent All Pairs Field Transforms for Optical Flow](https://github.com/princeton-vl/RAFT)
  * [AutoFlow: Learning a Better Training Set for Optical Flow](https://autoflow-google.github.io/)