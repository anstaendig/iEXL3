const tf = @import("qwen4_app_lib.zig");

pub export fn iexl3_lab_last_turn(session: *const tf.Session, prompt: [*]u32, prompt_count: usize, reply: [*]u32, capacity: usize) usize {
    const input = session.last_prompt.items;
    const output = session.last_ids.items;
    if (input.len != prompt_count or input.len == 0 or output.len == 0 or output.len > capacity) return 0;
    @memcpy(prompt[0..input.len], input);
    @memcpy(reply[0..output.len], output);
    return output.len;
}
