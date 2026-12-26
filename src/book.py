"""What the coaching is based on: Simon Needham, Archery: The Art of Repetition.

These are short notes in our own words, not excerpts, each with the PDF pages
it comes from so the archer can read the original. ``tags`` say when a note is
relevant: a group pattern from the diagnosis, something the archer reported, or
a focus chosen in the settings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

BOOK_TITLE = "Archery: The Art of Repetition — Simon Needham"


@dataclass(frozen=True)
class Note:
    id: str
    pages: str
    tags: Tuple[str, ...]
    text: str
    bows: Tuple[str, ...] = ("recurve", "compound", "barebow")


FINGERS = ("recurve", "barebow")  # advice about a finger release
SIGHTED = ("recurve", "compound")

NOTES: Tuple[Note, ...] = (
    Note("stance_weight", "152–153", ("loose", "reference", "posture"),
         "Stand with roughly 70% of the weight on the front of the feet and 30% on the heels, in firm flat shoes. "
         "Balance that drifts forward during the shot widens the group. Practise on a wobble board."),
    Note("feet_position", "157", ("horizontal", "tight_offset", "posture"),
         "If each end lands a little left or right of the one before, the feet may be landing differently. "
         "Mark the foot position. Opening or closing the stance slightly moves the whole group sideways."),
    Note("natural_alignment", "158–159", ("horizontal", "tight_offset", "reference", "posture", "string"),
         "Find the natural line by drawing with eyes open, settling on the point of focus, then closing the eyes and "
         "shooting, at first from about 3 m. If groups sit to one side, adjust the feet, not the arms."),
    Note("upright_spine", "154–156", ("loose", "vertical", "posture"),
         "Keep the torso upright and the spine straight. Leaning away from the target is common with a heavy bow, "
         "loads the back and makes chest clearance harder. Shooting with feet together makes balance easy to feel."),
    Note("tilt_from_hips", "158, 318–320", ("vertical", "posture"),
         "Change the shooting angle by tilting at the hips, never by raising or lowering the arms. If the arm-to-torso "
         "angle changes with distance or with the spot height, the archer is learning several different shots."),
    Note("relaxed_bow_hand", "160–161", ("horizontal", "vertical", "loose", "bow_hand_tense", "grip"),
         "A relaxed bow hand is easier to repeat than any fixed tension. A wrist that moves up and down makes groups "
         "tall; gripping twists the bow and makes them wide. Slide the hand up to the throat of the grip with a "
         "little string tension, let it settle, and keep it soft until the arrow hits."),
    Note("grip_shape", "356", ("horizontal", "grip"),
         "Pressure has to sit directly behind the bow. A grip that is higher or wider on one side pushes the bow off "
         "its centre line. From behind and above, the string should still cross the middle of the limb at full draw."),
    Note("finish_at_target", "161, 180, 213", ("loose", "vertical", "single_outlier", "protect", "bow_arm_dropped"),
         "The brain starts the next movement early, so muscles let go just before release. Treat the shot as finished "
         "only when the arrow hits. Keep the same time between release and lowering the bow at every distance."),
    Note("bow_arm_bones", "163–164", ("vertical", "loose", "bow_arm_dropped", "posture"),
         "Let bone carry the draw weight: a straight bow arm in line with the shoulders, pressing forward from the "
         "shoulder girdle like leaning on a wall. Losing the forward press lets the bow recoil and the arm drop."),
    Note("finger_placement", "165–166", ("vertical", "release_forced", "string"),
         "Keep the distance of the fingers above and below the nock the same every time; a change alters the limb "
         "angle and stretches the group vertically. Sit the string in the first finger joint with a relaxed forearm.",
         FINGERS),
    Note("vertical_string", "166", ("horizontal", "string"),
         "The drawing fingers decide whether the string stays vertical. Any twist turns the riser and makes the "
         "string swing sideways at release. Feel a vertical string from hook to loose. Do not correct with the bow "
         "hand, because that adds a second twist.", FINGERS),
    Note("light_draw", "167", ("loose", "reference", "fatigue_or_pain"),
         "Use only the muscles that do the drawing. Tensing the opposing muscles makes the bow feel heavier and "
         "tires the archer sooner. Draw as if the bow were light."),
    Note("same_draw_path", "167–170", ("vertical", "loose", "reference", "anchor"),
         "Draw straight back to the face along the same path, so that the muscles load and let go the same way. Touch "
         "the inside of the bow arm to start from the same place. Large corrections at full draw build tension in the "
         "neck and shoulders and make the release less consistent."),
    Note("shoulder_line", "167–170", ("horizontal", "loose", "posture"),
         "The draw shoulder reaches forward to hook the string and must come back into line during the draw. Leaving "
         "it forward is a common fault."),
    Note("back_muscles", "170–173", ("horizontal", "loose", "release_forced", "release"),
         "Drawing with the back puts the line of force behind the arrow. Drawing with the arm puts it in front of the "
         "body and leaves little follow-through. The hand flowing back is a result of using the back, not a movement "
         "to perform."),
    Note("feel_the_line", "174–175", ("release_forced", "release", "loose"),
         "Three ways to feel the back working: shoot with eyes closed at short range; link the fingers of both hands "
         "at the chin and expand until they part; or draw with an elbow sling."),
    Note("anchor_without_push", "176", ("vertical", "anchor_unclear", "anchor"),
         "Bring the string to the face, not the head to the string. Pushing the hand up under the chin lifts the draw "
         "elbow and breaks the line, and the group grows. Once placed, the string should not slide on the face."),
    Note("even_expansion", "176–177", ("reference", "vertical", "aim_too_long", "anchor"),
         "At full draw keep equal pressure in front of and behind the string, with a little room left to expand. "
         "Expansion comes from both sides together, not from breathing in."),
    Note("clicker", "177–179", ("vertical", "aim_too_long", "release"),
         "Reach full draw with about 2 mm left under the clicker. Too much left makes the expansion slow and uneven. "
         "Release on the click; any pause after it adds inconsistency.", ("recurve",)),
    Note("train_or_practise", "211", ("protect", "reference"),
         "Training changes one part of the shot. Practice lets the shot run and is scored like a competition. Decide "
         "which one the session is before starting."),
    Note("diary", "211–213", ("horizontal", "vertical", "loose", "wind_or_equipment"),
         "Write down arrows, distance, score and every adjustment. Patterns show up in the record that single ends "
         "hide."),
    Note("big_things_first", "212–213", ("loose", "reference"),
         "Work on one area, starting with the one that costs the most. Finger details do not matter while the bow arm "
         "is unsteady. A change needs around a thousand good shots to become automatic, so two or three ends are "
         "never enough to judge it by feel."),
    Note("feel_then_look", "213, 326", ("single_outlier", "protect", "focus"),
         "Shoot, feel the shot, then look where it went. Knowing what a good shot felt like is worth more than "
         "knowing the score. Do not lean towards the scope as the arrow leaves."),
    Note("shoot_for_groups", "215", ("loose", "fatigue_or_pain", "reference"),
         "To train grouping, shoot ends of seven, eight or ten arrows and set a limit such as the 8 ring. Odd numbers "
         "keep the archer from counting the score."),
    Note("quiet_task", "233–234", ("protect", "release_forced", "aim_too_long", "focus"),
         "Give the conscious mind one still task, such as a relaxed bow hand, the string picture or the feet on the "
         "ground. Thinking about a moving part exaggerates it and spreads the group."),
    Note("late_arrow", "235", ("single_outlier", "focus"),
         "If the same arrow of an end keeps escaping, tiredness may have become an expectation. Draw it, let down, "
         "put it back in the quiver, then take an arrow again as if starting fresh."),
    Note("feast_or_forget", "236", ("single_outlier", "protect", "focus"),
         "Dwell on good shots and let poor ones go. A strong reaction to a miss teaches the miss. After a good group, "
         "remember how it felt."),
    Note("say_what_to_do", "244–246", ("focus", "bow_arm_dropped"),
         "Phrase the cue as what to do. 'Keep the bow arm up' works; 'do not drop it' puts dropping in mind."),
    Note("good_group_wrong_place", "247", ("tight_offset",),
         "A tight group away from the centre is good news: the shot repeats, so only the aim needs to move."),
    Note("rehearse", "249–252", ("focus", "protect", "single_outlier"),
         "Before each shot, pick the point of focus and rehearse the whole shot once with its feel, ending in the "
         "ten. Then shoot the shot just rehearsed."),
    Note("arousal", "255–257", ("aim_too_long", "focus"),
         "Each archer has a level of alertness that shoots best. To come down, take a slightly deep breath, hold it "
         "for two seconds and breathe out slowly."),
    Note("concentration_switch", "258–259", ("focus", "protect", "single_outlier", "aim_too_long"),
         "Concentrate for one shot at a time. Start with a fixed signal, such as fingers on the string, and stop at "
         "impact. Trying to concentrate all day wears the archer out."),
    Note("string_clearance", "313–317", ("single_outlier", "horizontal", "wind_or_equipment"),
         "An occasional stray arrow can come from the string touching the chest, sleeve or bracer. Dust the bracer "
         "with powder to see a mark. If it touches, check a hand set too deep in the grip, or a bow shoulder too far "
         "forward."),
    Note("wind_body", "321–324", ("horizontal", "loose", "wind_or_equipment"),
         "Wind enlarges groups mostly by moving the body, not the arrow. Do not fight it: sway and come back with "
         "relaxed muscles. Choose moments of similar wind, and leave enough time for every arrow."),
    Note("wind_aim_off", "322–323", ("tight_offset", "wind_or_equipment"),
         "In changing wind keep the sight central and aim off by a colour, then adjust from where the last arrow "
         "landed. Move the sight only for a light, steady wind.", SIGHTED),
    Note("rain", "324–325", ("vertical", "wind_or_equipment"),
         "Rain lowers arrows. Keep the bow either dry or evenly wet, flick the string before the first arrow, and "
         "keep the normal rhythm."),
    Note("sight_marks", "328", ("tight_offset",),
         "Record accurate sight marks for height and side at each distance, with the conditions, and check them with "
         "a couple of ends.", SIGHTED),
    Note("light", "329–330", ("vertical", "tight_offset", "wind_or_equipment"),
         "Changing light changes the pupil and the string picture, which moves groups up or down. Shoot an end either "
         "all in sun or all in shade, and wear a brim or visor."),
    Note("tune_when_steady", "331, 357", ("wind_or_equipment", "loose"),
         "Tune only when shooting well, in calm air and at a comfortable distance. Compare groups of about two dozen "
         "arrows per setting. Constant adjusting takes time away from the shot itself."),
    Note("group_by_distance", "339–341", ("wind_or_equipment", "loose"),
         "Compare group size across distances. Relatively large groups up close suggest contact with the body, rest "
         "or button. Relatively large groups far away suggest arrows losing speed, or the head rising to watch them."),
    Note("tab", "354–355", ("vertical", "release_forced", "string"),
         "A tab slot much wider than the nock lets the fingers sit high or low and stretches the group vertically. "
         "Excess leather or a thick face makes the release less consistent.", FINGERS),
)
NOTES_BY_ID: Dict[str, Note] = {note.id: note for note in NOTES}

# Which notes stand behind each prepared card.
CARD_NOTES = {
    "string_vertical": "vertical_string",
    "bow_hand_relaxed": "relaxed_bow_hand",
    "finish_to_target": "finish_at_target",
    "same_draw_path": "same_draw_path",
    "release_from_back": "back_muscles",
    "anchor_balance": "anchor_without_push",
    "body_alignment": "upright_spine",
    "big_things_first": "big_things_first",
    "diary_experiment": "diary",
    "quiet_mind": "quiet_task",
    "focus_trigger": "concentration_switch",
    "feel_then_check": "feel_then_look",
    "group_then_adjust": "good_group_wrong_place",
    "scoreless_groups": "shoot_for_groups",
    "clearance_check": "string_clearance",
    "wind_sway": "wind_body",
    "hip_tilt": "tilt_from_hips",
    "foot_marks": "feet_position",
}


def find_notes(
    *,
    diagnosis: str,
    self_report: str = "none",
    focus: Iterable[str] = (),
    bow: str = "recurve",
    question: str = "",
    card_id: Optional[str] = None,
    limit: int = 9,
) -> List[Note]:
    """Notes that fit this end, most relevant first."""
    wanted = set(focus)
    words = question.lower()
    keywords = {
        "wind": "wind_or_equipment", "风": "wind_or_equipment", "風": "wind_or_equipment",
        "anchor": "anchor", "锚": "anchor", "アンカー": "anchor",
        "release": "release", "撒放": "release", "离弦": "release", "離れ": "release", "リリース": "release",
        "grip": "grip", "握": "grip", "グリップ": "grip",
        "string": "string", "弦": "string",
        "focus": "focus", "nerv": "focus", "紧张": "focus", "緊張": "focus", "集中": "focus", "专注": "focus",
        "stance": "posture", "站": "posture", "姿势": "posture", "姿勢": "posture", "肩": "posture",
        "clicker": "aim_too_long", "响片": "aim_too_long", "クリッカー": "aim_too_long",
        "rain": "wind_or_equipment", "雨": "wind_or_equipment", "tun": "wind_or_equipment", "调": "wind_or_equipment",
    }
    asked = {tag for word, tag in keywords.items() if word in words}

    def score(note: Note) -> float:
        value = 3.0 * (diagnosis in note.tags) + 2.0 * len(wanted & set(note.tags)) + 4.0 * len(asked & set(note.tags))
        value += 4.0 * (self_report in note.tags)
        return value + 10.0 * (note.id == CARD_NOTES.get(card_id or ""))

    ranked = sorted((note for note in NOTES if bow in note.bows), key=score, reverse=True)
    return [note for note in ranked[:limit] if score(note) > 0]


def as_prompt(notes: Iterable[Note]) -> str:
    return "\n".join(f"[{note.id}] (p. {note.pages}) {note.text}" for note in notes)


def source_of(note: Note) -> Dict[str, Any]:
    return {"id": note.id, "title": BOOK_TITLE, "pdf_pages": note.pages}
