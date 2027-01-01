import { X } from 'lucide-react'
import { type RefObject } from 'react'

export function About({ dialog }: { dialog: RefObject<HTMLDialogElement | null> }) {
  return (
    <dialog ref={dialog} className="about" aria-labelledby="about-title" onClick={(e) => e.target === e.currentTarget && e.currentTarget.close()}>
      <div className="about-body">
        <button className="icon-button about-close" onClick={() => dialog.current?.close()} aria-label="Close">
          <X size={18} strokeWidth={1.5} />
        </button>
        <h2 id="about-title">How a video becomes a 3D raid</h2>
        <p>
          In kabaddi, one raider enters the other half, touches defenders and must come back. The defenders try to hold the raider. Here you see
          2.8 seconds of a raid from a match in Japan in 2015.
        </p>
        <h3>From the video to 3D</h3>
        <ol>
          <li>The painted lines give the position of the camera in each frame. The lines fit with a median error of 0.7 pixels.</li>
          <li>SAM 2 follows each player through the tackle.</li>
          <li>SAM 3D Body estimates a 3D body for each player in each frame.</li>
          <li>The bodies go onto the court in metres, with the feet on the floor.</li>
        </ol>
        <h3>What is not exact</h3>
        <p>
          One camera cannot see everything. Turn on "Hidden parts" to see where the model had to guess. Distances are estimates and nobody has
          measured their error. A man stands in front of the camera. Two defenders walk behind him after 1.2 and 1.4 seconds and a third after 2.4 seconds, so they leave the replay there. The distance and the free space count only the defenders you see.
        </p>
        <h3>Sources</h3>
        <p>
          Video: <a href="https://commons.wikimedia.org/wiki/File:Kabaddi-japan-2015-10-4.webm">Kabaddi-japan-2015-10-4.webm</a> by Nesnad,{' '}
          <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>, cut, with blurred faces. The pictures and the 3D scene made
          from it have the same licence.
        </p>
      </div>
    </dialog>
  )
}
