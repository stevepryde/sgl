//! A placed model's presentation state and whether it moves.
use super::identity::ModelId;
use glam::Mat4;

/// What a scene shows of an instance. `Scene::add_instance` and
/// `Scene::set_instance` take it; `Scene::instance` returns it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstanceState {
    pub model: ModelId,
    /// Model to world. Finite and invertible.
    pub pose: Mat4,
    /// The main camera draws it.
    pub visible: bool,
    /// Eligible for shadows, reflections and probe captures. Mobility
    /// determines whether dynamic diffuse GI rays also see it.
    pub capture_visible: bool,
}

impl InstanceState {
    /// `model` at the world origin, unturned and unscaled, shown to the main
    /// camera and every other view, as Godot's `MeshInstance3D` is visible
    /// and casts shadows by default. Set what differs and take the rest with
    /// `..InstanceState::new(model)`.
    pub fn new(model: ModelId) -> Self {
        Self {
            model,
            pose: Mat4::IDENTITY,
            visible: true,
            capture_visible: true,
        }
    }
}

/// Whether an instance moves, chosen when it is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mobility {
    /// Expected to stay as it was added. Probe captures include it and
    /// it writes no motion. Participates in dynamic diffuse GI.
    Static,
    /// Writes motion, casts direct shadows and appears in reflections.
    /// Receives dynamic diffuse GI without blocking or emitting into it.
    Moving,
    /// Moves like `Moving`, but changes diffuse transport like static geometry.
    /// Use for doors, shutters, moving walls and moving indirect emitters.
    MovingStructure,
}

impl Mobility {
    pub(crate) fn is_moving(self) -> bool {
        match self {
            Self::Static => false,
            Self::Moving | Self::MovingStructure => true,
        }
    }

    pub(crate) fn contributes_to_gi(self) -> bool {
        match self {
            Self::Static | Self::MovingStructure => true,
            Self::Moving => false,
        }
    }

    pub(crate) fn draw_kind(self) -> Self {
        if self.is_moving() {
            Self::Moving
        } else {
            Self::Static
        }
    }
}
