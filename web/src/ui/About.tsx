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
          <li>The report comes from the 3D positions. Nobody wrote it by hand.</li>
        </ol>
        <h3>How the numbers work</h3>
        <p>
          A speed is the movement in 1/3 second. It says "not sure" when another person covers the player. The way home is the part of the mid line
          that the raider reaches first, if everybody keeps their speed for 0.3 seconds and then runs equally fast. The hold shows where the two 3D
          bodies touch.
        </p>
        <h3>What is not exact</h3>
        <p>
          One camera cannot see everything. Turn on "Hidden parts" to see where the model had to guess. The feet of the 3D players are
          10 to 14 cm away from their feet in the video (median). The real error in 3D is not measured. A man stands in front of the camera. Two defenders walk behind him after 1.2 and 1.4 seconds and a third after 2.4 seconds, so they leave the replay there. The distance and the way home count only the defenders you see.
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
