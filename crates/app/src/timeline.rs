use gpui_kit::prelude::*;
use gpui_kit::{Context, Entity, Window, div};
use crate::session::Session;
pub struct Timeline { _s: Entity<Session> }
impl Timeline { pub fn new(s: Entity<Session>, _: &mut Window, _: &mut Context<Self>) -> Self { Self { _s: s } } }
impl Render for Timeline { fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement { div() } }
