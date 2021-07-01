# Welcome to the CDVD-TSP wiki!

## Notes
* Original code used a patch size of 256 pixels
* All train/ground truth data is 1280w x 720h pixels
* Model takes in 3 frames to reconstruct 1 center frame
* Implementation takes 5 frames reduces to 3 frames and then to 1 frame
* On an Nvidia RTX 2060 Super GPU with 8gb
  * Testing for DVD
    * 5 frames takes about 0:51:00 per epoch
    * 3 frames takes about 0:16:00 per epoch
  * Patch size 256 & 5 frames: maximum batch size is 3 (original settings)
    * Training for DVD takes about 1:10:00 per epoch
  * Patch size 448 & 5 frames: maximum batch size is 1
  * Patch size 720 & 3 frames: maximum batch size is 1
* Most researchers seem to have either Dual GPUs or a single GPU with a large amount of memory
* Training takes a lot more GPU memory than Testing due to [Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html)
* Testing is using a batch size of 1 and uses the full image size
  * Increasing batch size increases the amount of Shared GPU Memory used but does not seem to increase performance.
* Loss function is `1*L1+2*HEM`

## Currently testing
* Changed to just use 3 frames to train/test the model. Can switch to 5 or 7 to evaluate after the model is trained.
* Changed loss function to `0.84*MSL + 0.16(L1)`
  * `MSL = (1 - MS-SSIM)` Needed so that it acts like a loss function
  * The research for "Loss Functions For Image Restoration With Neural Networks" indicates that this loss function gives results that are more visually appealing.
  * [Research Paper](https://arxiv.org/pdf/1511.08861.pdf)
  * [Source Code](https://github.com/NVlabs/PL4NN)
  * [Supplementary Material](http://research.nvidia.com/publication/loss-functions-image-restoration-neural-networks)
  * Used MM-SSIM function from [Fast and differentiable MS-SSIM and SSIM for pytorch. ](https://github.com/VainF/pytorch-msssim)
* Changed scheduler from `StepLR` to `OneCycleLR` and changed optimizer from `Adam` to `AdamW` to implement [Super-Convergence](https://towardsdatascience.com/super-convergence-with-just-pytorch-c223c0fc1e51)
  * A better explanation of [The 1cycle policy](https://sgugger.github.io/the-1cycle-policy.html)
  * Implemented [PyTorch learning rate finder](https://github.com/davidtvs/pytorch-lr-finder)
    * For loss function `0.84*MSL+0.16*L1` the ranges is `min_lr = 6e-5` to `max_lr = 2.5e-4`
      * This is with 5 frames, batch size of 3, and patch size of 256
    * For original loss function `1*L1+2*HEM` the ranges is `min_lr = 3e-5` to `max_lr = 8e-5`
      * Original starting `lr = 1e-4` which is far above the range that is stable
* Changed patch size to 720 pixels with a batch size of 1.
  * This maxes out a Nvidia RTX 2060 Super GPU with 8gb
  * I felt the patch size was so small that it could miss a lot of motion in frames because the location of the patch window is random.

## To Do
* If results are still insufficient will change the flow model. Looking at the following code
  * [RAFT: Recurrent All Pairs Field Transforms for Optical Flow](https://github.com/princeton-vl/RAFT)
  * [AutoFlow: Learning a Better Training Set for Optical Flow](https://autoflow-google.github.io/)