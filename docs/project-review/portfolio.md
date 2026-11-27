# Music generation

## Project card

I trained a music generator and got pretty good drones out of it. Getting a drum pattern to go somewhere was harder. I tried predicting audio tokens, generating stereo sound with diffusion, and taking both approaches to Brown’s Oscar cluster.

**Card image** · [One minute of generated sound](media/one-minute.png)  
**Image description** · A spectrogram of a one-minute stereo diffusion generation. Time runs left to right and brighter colors mark stronger frequencies.  
**Audio button** · [Hear the model](media/ld-oscar.mp3)

## Project detail

The experiment started with one ten-second clip. I wanted to know whether a small model could reproduce that sound before asking it to invent anything. By the end I had built a pipeline for about 500 hours of audio and trained a 383-million-parameter stereo diffusion model.

Play the same seed twice to hear what changed. The two clips below came from the same model design, once after 2,500 updates and again after 20,000. You can hear what more training bought and decide which changes actually matter.

[Early checkpoint](media/ar-early.mp3) · [Later checkpoint](media/ar-late.mp3)

Drones worked well. Sometimes a model picked up drums or pads from a prompt, but I wanted it to carry the idea further. I stopped when the larger runs stopped giving me enough audible progress to justify the data and compute they needed.

## Assets for the portfolio edit

The spectrogram and full-minute sample belong together. For a shorter project card, use the card paragraph and audio button. The checkpoint pair and [context-length figure](media/context.png) fit the longer project detail. All audio candidates are local pending Kyle’s publication review. The [listening gallery](listen.html) plays them without a server.
